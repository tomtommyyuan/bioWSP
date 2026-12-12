"""Hand-written lineage classifier from promoter methylation (no training).

Idea: a CpG-poor promoter of a cell-type-specific gene is methylated in cells that
do not use the gene and loses methylation in the cells that express it.  For each
marker gene g we form a normalised "hypomethylation" score

    d_g = (median_g - x_g) / max(median_g - p1_g, FLOOR)

(0 = as methylated as a typical sample, ~1 = as unmethylated as the most extreme
training sample).  The median / 1st-percentile come from the label-free table in
TASK.md.  Hidden ReLU units each average d over a small set of markers of one cell
type (a "program") and fire only above a threshold; each unit votes for its
lineage.  Epithelium is the default (largest, most heterogeneous class) when no
program fires.
"""
import numpy as np

# gene: (1st pct, median, 99th pct) from TASK.md (only genes used here)
STATS = {
    "FABP4": (0.05, 0.73, 0.94), "CD300LG": (0.12, 0.38, 0.68),
    "AGER": (0.48, 0.81, 0.93), "ALPP": (0.48, 0.80, 0.94), "MS4A15": (0.31, 0.67, 0.88),
    "SFTPC": (0.24, 0.75, 0.92), "SFTPA1": (0.07, 0.74, 0.94), "SFTPA2": (0.21, 0.70, 0.93),
    "MS4A1": (0.05, 0.70, 0.89), "FCRL1": (0.07, 0.50, 0.84), "VPREB3": (0.40, 0.88, 0.96),
    "MRGPRX3": (0.33, 0.60, 0.95),
    "MMP13": (0.71, 0.91, 0.96),
    "LALBA": (0.63, 0.84, 0.95), "BTN1A1": (0.67, 0.89, 0.96),
    "MYBPC3": (0.05, 0.80, 0.94), "TECRL": (0.05, 0.74, 0.94), "TNNT2": (0.05, 0.56, 0.92),
    "CDHR4": (0.41, 0.75, 0.94), "CROCC2": (0.06, 0.57, 0.89), "DNAH5": (0.27, 0.66, 0.93),
    "UPK1A": (0.23, 0.74, 0.90), "FXYD4": (0.41, 0.84, 0.95), "AQP2": (0.70, 0.87, 0.96),
    "AQP8": (0.04, 0.76, 0.95), "MS4A12": (0.52, 0.82, 0.96), "CD177": (0.12, 0.49, 0.92),
    "KRTAP1-1": (0.26, 0.67, 0.91),
    "SELE": (0.23, 0.81, 0.95), "PYY": (0.21, 0.44, 0.68), "INSL5": (0.36, 0.84, 0.96),
    "GYPB": (0.60, 0.87, 0.97), "SLC4A1": (0.56, 0.81, 0.95),
    "AMY2A": (0.09, 0.89, 0.99), "CELA2B": (0.06, 0.91, 0.97), "CELA3A": (0.03, 0.86, 0.96),
    "CLDN19": (0.12, 0.73, 0.96), "CCL11": (0.36, 0.72, 0.92), "VEGFD": (0.23, 0.61, 0.87),
    "GKN1": (0.14, 0.59, 0.93), "ATP4B": (0.55, 0.84, 0.94), "GHRL": (0.08, 0.72, 0.95),
    "PAEP": (0.54, 0.80, 0.93), "MMP26": (0.18, 0.48, 0.87),
    "ANGPTL6": (0.06, 0.74, 0.91), "MBL2": (0.43, 0.85, 0.95), "CYP8B1": (0.11, 0.85, 0.94),
    "CCL16": (0.09, 0.91, 0.96), "IBSP": (0.21, 0.55, 0.89), "TREM2": (0.18, 0.75, 0.96),
    "MEPE": (0.61, 0.91, 0.97), "GRIP1": (0.08, 0.65, 0.93),
    "MUC2": (0.36, 0.81, 0.95), "CLCA1": (0.42, 0.80, 0.95),
    "DEFA4": (0.42, 0.80, 0.96), "DEFA3": (0.45, 0.83, 0.95), "DEFA1B": (0.28, 0.80, 0.95),
    "CD1E": (0.07, 0.34, 0.85), "TRAF1": (0.02, 0.78, 0.95),
    "CCL21": (0.52, 0.88, 0.97), "LRRC15": (0.13, 0.26, 0.52), "MMRN1": (0.03, 0.59, 0.95),
    "UPK3B": (0.05, 0.53, 0.79), "P2RY12": (0.11, 0.83, 0.97),
    "NCR1": (0.11, 0.40, 0.74), "FGFBP2": (0.25, 0.53, 0.86), "SH2D1B": (0.65, 0.86, 0.96),
    "OPALIN": (0.29, 0.78, 0.95), "MOG": (0.34, 0.81, 0.94), "ST18": (0.17, 0.83, 0.94),
    "INS": (0.28, 0.78, 0.94), "PPY": (0.71, 0.86, 0.95), "SLC30A8": (0.03, 0.81, 0.96),
    "BEST4": (0.71, 0.86, 0.96), "KCNMB1": (0.04, 0.44, 0.82),
    "KLK3": (0.42, 0.66, 0.93), "ACP3": (0.04, 0.39, 0.87), "KLK2": (0.53, 0.74, 0.90),
    "FABP6": (0.56, 0.75, 0.93), "MEP1B": (0.16, 0.77, 0.96), "RBP2": (0.22, 0.94, 0.99),
    "SLC22A6": (0.35, 0.73, 0.90), "CLTRN": (0.04, 0.47, 0.83), "SLC22A12": (0.37, 0.71, 0.86),
    "S100B": (0.05, 0.63, 0.83), "OVGP1": (0.35, 0.67, 0.89), "OBP2A": (0.33, 0.71, 0.88),
    "SCGB1D1": (0.34, 0.62, 0.91), "CA6": (0.68, 0.93, 0.96), "SMR3B": (0.24, 0.75, 0.95),
    "PRB3": (0.62, 0.88, 0.97), "MUC7": (0.36, 0.64, 0.93),
    "MYL1": (0.56, 0.81, 0.93), "MYH2": (0.20, 0.58, 0.89), "MYOG": (0.60, 0.86, 0.94),
    "LCE2B": (0.40, 0.69, 0.92), "IGFL1": (0.34, 0.62, 0.89), "KPRP": (0.31, 0.60, 0.84),
    "TRBV6-5": (0.42, 0.75, 0.89), "TRBV6-6": (0.16, 0.81, 0.92), "TRAV13-1": (0.57, 0.78, 0.87),
    "DEFA6": (0.43, 0.83, 0.95), "DEFA5": (0.44, 0.74, 0.96), "ITLN2": (0.59, 0.80, 0.92),
    "PLD4": (0.15, 0.85, 0.96), "CPA3": (0.42, 0.88, 0.99),
    "FPR2": (0.37, 0.63, 0.78), "LILRA5": (0.32, 0.57, 0.74), "LIPN": (0.18, 0.82, 0.97),
}

FLOOR = 0.25  # minimum normaliser, so narrow-range promoters do not amplify noise

# (class, [(gene, weight), ...], threshold, output weight)
# The unit computes relu( sum_g w_g d_g / sum_{w_g>0} w_g  - threshold ).
UNITS = [
    # ---------------- epithelial programs (one organ each) ----------------
    ("epithelial", [("SFTPC", 1), ("SFTPA1", 1), ("SFTPA2", 1)], 0.30, 8.0),          # lung AT2
    ("epithelial", [("AGER", 1), ("MS4A15", 1), ("ALPP", 0.5)], 0.35, 6.0),           # lung AT1
    ("epithelial", [("CDHR4", 1), ("DNAH5", 1), ("CROCC2", 0.5)], 0.35, 6.0),         # airway ciliated
    ("epithelial", [("MBL2", 1), ("CYP8B1", 1), ("CCL16", 1), ("ANGPTL6", 1)], 0.30, 8.0),  # hepatocyte
    ("epithelial", [("AMY2A", 1), ("CELA2B", 1), ("CELA3A", 1)], 0.30, 8.0),          # acinar
    ("epithelial", [("AQP8", 1), ("MS4A12", 1), ("MUC2", 1), ("CLCA1", 1), ("BEST4", 0.3)], 0.30, 8.0),  # colon
    ("epithelial", [("FABP6", 1), ("MEP1B", 1), ("RBP2", 1), ("DEFA5", 0.7), ("DEFA6", 0.7),
                    ("ITLN2", 0.5)], 0.30, 8.0),                                       # small intestine
    ("epithelial", [("GKN1", 1), ("ATP4B", 1)], 0.35, 7.0),                            # stomach
    ("epithelial", [("KLK3", 1), ("KLK2", 1), ("ACP3", 0.5)], 0.35, 7.0),              # prostate
    ("epithelial", [("SLC22A6", 1), ("CLTRN", 0.7), ("SLC22A12", 1)], 0.35, 7.0),      # kidney PT
    ("epithelial", [("FXYD4", 1), ("AQP2", 0.7), ("CLDN19", 0.7)], 0.35, 6.0),         # kidney distal / CD
    ("epithelial", [("LCE2B", 1), ("IGFL1", 1), ("KPRP", 1), ("LIPN", 1), ("KRTAP1-1", 0.7),
                    ("MRGPRX3", 0.5)], 0.30, 7.0),                                     # keratinocyte / squamous
    ("epithelial", [("LALBA", 1), ("BTN1A1", 1)], 0.40, 5.0),                          # breast luminal
    ("epithelial", [("UPK1A", 1), ("UPK3B", 0.5)], 0.40, 5.0),                         # urothelium
    ("epithelial", [("OVGP1", 1), ("OBP2A", 1), ("SCGB1D1", 1), ("PAEP", 0.7),
                    ("MMP26", 0.5)], 0.35, 6.0),                                       # Mullerian secretory
    ("epithelial", [("CA6", 1), ("SMR3B", 1), ("PRB3", 1), ("MUC7", 1)], 0.35, 5.0),   # salivary-type glands
    # ---------------- endothelial ----------------
    ("endothelial", [("SELE", 1), ("MMRN1", 1), ("FABP4", 1), ("CD300LG", 0.6),
                     ("CCL21", 0.3)], 0.30, 9.0),
    ("endothelial", [("SELE", 1), ("MMRN1", 1)], 0.45, 4.0),
    # ---------------- lymphoid ----------------
    ("lymphoid", [("MS4A1", 1), ("FCRL1", 1), ("VPREB3", 1)], 0.30, 9.0),              # B cells
    ("lymphoid", [("TRBV6-6", 1), ("TRBV6-5", 1), ("TRAV13-1", 0.7), ("TRAF1", 0.5)], 0.30, 9.0),  # T cells
    ("lymphoid", [("NCR1", 1), ("FGFBP2", 1), ("SH2D1B", 1)], 0.30, 8.0),              # NK / cytotoxic
    # ---------------- myeloid ----------------
    ("myeloid", [("CD177", 1), ("DEFA4", 1), ("DEFA3", 1), ("DEFA1B", 1), ("FPR2", 0.7),
                 ("LILRA5", 0.7)], 0.30, 9.0),                                         # granulocytes
    ("myeloid", [("FPR2", 1), ("LILRA5", 1), ("TREM2", 1), ("PLD4", 0.5), ("CD1E", 0.3)], 0.30, 8.0),  # mono / macro
    ("myeloid", [("GYPB", 1), ("SLC4A1", 1), ("CPA3", 0.5)], 0.35, 7.0),               # erythroid progenitors
    # ---------------- mesenchymal ----------------
    ("mesenchymal", [("CCL11", 1), ("VEGFD", 1), ("LRRC15", 0.5)], 0.35, 7.0),         # fibroblasts
    ("mesenchymal", [("FABP4", 1), ("S100B", 0.4), ("SELE", -0.5), ("MMRN1", -0.5),
                     ("TREM2", -0.5)], 0.40, 6.0),                                     # adipocytes
    ("mesenchymal", [("IBSP", 1), ("MEPE", 0.7), ("MMP13", 0.7)], 0.35, 7.0),          # osteoblasts
    ("mesenchymal", [("KCNMB1", 1), ("VEGFD", 0.5)], 0.45, 5.0),                       # smooth muscle
    # ---------------- neural ----------------
    ("neural", [("OPALIN", 1), ("MOG", 1), ("ST18", 1), ("S100B", 0.5)], 0.30, 9.0),   # oligodendrocytes
    ("neural", [("GRIP1", 1), ("ST18", 0.5), ("S100B", -0.3), ("SLC30A8", -0.5)], 0.45, 5.0),  # neurons (weak)
    # ---------------- endocrine ----------------
    ("endocrine", [("SLC30A8", 1), ("INS", 1), ("PPY", 0.3), ("ST18", 0.3)], 0.30, 10.0),  # islet
    ("endocrine", [("PYY", 1), ("INSL5", 1), ("GHRL", 0.7)], 0.35, 8.0),               # enteroendocrine
    # ---------------- striated muscle ----------------
    ("striated_muscle", [("MYBPC3", 1), ("TECRL", 1), ("TNNT2", 1)], 0.30, 10.0),      # cardiomyocyte
    ("striated_muscle", [("MYL1", 1), ("MYH2", 1), ("MYOG", 1)], 0.30, 10.0),          # skeletal muscle
]

# Default: with no program firing, call the large heterogeneous epithelial class.
BIAS = {"epithelial": 0.6}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    F, C, H = len(features), len(classes), len(UNITS)

    W1 = np.zeros((H, F))
    b1 = np.zeros(H)
    W2 = np.zeros((C, H))
    for j, (cls, genes, thr, wout) in enumerate(UNITS):
        genes = [(g, w) for g, w in genes if g in idx and g in STATS]
        norm = sum(w for _, w in genes if w > 0)
        for g, w in genes:
            p1, med, _ = STATS[g]
            scale = max(med - p1, FLOOR)
            a = w / norm
            # a * (med - x) / scale
            W1[j, idx[g]] += -a / scale
            b1[j] += a * med / scale
        b1[j] -= thr
        W2[cidx[cls], j] = wout

    b = np.zeros(C)
    for c, v in BIAS.items():
        b[cidx[c]] = v

    return {
        "W0": np.zeros((C, F)),
        "b": b,
        "W1": W1,
        "b1": b1,
        "W2": W2,
    }
