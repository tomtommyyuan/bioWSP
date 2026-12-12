import numpy as np

# (1st percentile, median) of each used promoter over the training samples, copied from TASK.md (label-free).
STATS = {
    "SFTPC": (0.24, 0.75), "SFTPA1": (0.07, 0.74), "SFTPA2": (0.21, 0.70), "AGER": (0.48, 0.81),
    "CDHR4": (0.41, 0.75), "CROCC2": (0.06, 0.57), "DNAH5": (0.27, 0.66),
    "CCL16": (0.09, 0.91), "CYP8B1": (0.11, 0.85), "MBL2": (0.43, 0.85), "ANGPTL6": (0.06, 0.74),
    "CELA3A": (0.03, 0.86), "CELA2B": (0.06, 0.91), "AMY2A": (0.09, 0.89),
    "AQP8": (0.04, 0.76), "MS4A12": (0.52, 0.82), "CLCA1": (0.42, 0.80), "MUC2": (0.36, 0.81),
    "FABP6": (0.56, 0.75), "MEP1B": (0.16, 0.77), "RBP2": (0.22, 0.94), "DEFA5": (0.44, 0.74),
    "DEFA6": (0.43, 0.83), "ITLN2": (0.59, 0.80),
    "GKN1": (0.14, 0.59), "ATP4B": (0.55, 0.84), "CHST4": (0.03, 0.27), "GHRL": (0.08, 0.72),
    "SLC22A6": (0.35, 0.73), "SLC22A12": (0.37, 0.71), "CLTRN": (0.04, 0.47), "AQP2": (0.70, 0.87),
    "FXYD4": (0.41, 0.84), "CLDN19": (0.12, 0.73),
    "UPK1A": (0.23, 0.74), "UPK3B": (0.05, 0.53),
    "KLK3": (0.42, 0.66), "KLK2": (0.53, 0.74), "ACP3": (0.04, 0.39),
    "KRTAP1-1": (0.26, 0.67), "LCE2B": (0.40, 0.69), "KPRP": (0.31, 0.60), "LIPN": (0.18, 0.82),
    "IGFL1": (0.34, 0.62),
    "MUC7": (0.36, 0.64), "SMR3B": (0.24, 0.75), "PRB3": (0.62, 0.88), "CA6": (0.68, 0.93),
    "LALBA": (0.63, 0.84), "BTN1A1": (0.67, 0.89),
    "OVGP1": (0.35, 0.67), "PAEP": (0.54, 0.80), "MMP26": (0.18, 0.48),
    "CD300LG": (0.12, 0.38), "FABP4": (0.05, 0.73), "MMRN1": (0.03, 0.59), "SELE": (0.23, 0.81),
    "MS4A1": (0.05, 0.70), "FCRL1": (0.07, 0.50), "VPREB3": (0.40, 0.88),
    "TRAF1": (0.02, 0.78), "TRBV6-6": (0.16, 0.81), "TRBV6-5": (0.42, 0.75), "TRAV13-1": (0.57, 0.78),
    "PTCRA": (0.27, 0.82),
    "NCR1": (0.11, 0.40), "SH2D1B": (0.65, 0.86), "FGFBP2": (0.25, 0.53),
    "CD177": (0.12, 0.49), "FPR2": (0.37, 0.63), "DEFA4": (0.42, 0.80), "DEFA3": (0.45, 0.83),
    "DEFA1B": (0.28, 0.80), "LILRA5": (0.32, 0.57), "TREM2": (0.18, 0.75), "P2RY12": (0.11, 0.83),
    "GYPB": (0.60, 0.87), "SLC4A1": (0.56, 0.81),
    "CCL11": (0.36, 0.72), "LRRC15": (0.13, 0.26), "VEGFD": (0.23, 0.61), "KCNMB1": (0.04, 0.44),
    "IBSP": (0.21, 0.55), "MEPE": (0.61, 0.91), "MMP13": (0.71, 0.91),
    "OPALIN": (0.29, 0.78), "MOG": (0.34, 0.81), "ST18": (0.17, 0.83),
    "GRIP1": (0.08, 0.65), "PCDH15": (0.03, 0.19),
    "INS": (0.28, 0.78), "SLC30A8": (0.03, 0.81), "PPY": (0.71, 0.86), "PYY": (0.21, 0.44),
    "INSL5": (0.36, 0.84),
    "MYBPC3": (0.05, 0.80), "TECRL": (0.05, 0.74), "TNNT2": (0.05, 0.56),
    "MYL1": (0.56, 0.81), "MYH2": (0.20, 0.58), "MYOG": (0.60, 0.86),
}

# Cell-type detectors: (class, output weight, threshold, {gene: weight}). Positive gene weight means
# "promoter hypomethylated in this cell type"; negative means evidence against it.
GROUPS = [
    ("epithelial", 1.0, 0.30, {"SFTPC": 1, "SFTPA1": 1, "SFTPA2": 1, "AGER": 1}),           # lung alveolar
    ("epithelial", 1.0, 0.30, {"CDHR4": 1, "CROCC2": 1, "DNAH5": 1}),                        # airway ciliated
    ("epithelial", 1.0, 0.30, {"CCL16": 1, "CYP8B1": 1, "MBL2": 1, "ANGPTL6": 1}),           # hepatocyte
    ("epithelial", 1.0, 0.30, {"CELA3A": 1, "CELA2B": 1, "AMY2A": 1}),                       # pancreatic acinar
    ("epithelial", 1.0, 0.30, {"AQP8": 1, "MS4A12": 1, "CLCA1": 1, "MUC2": 1}),              # colon
    ("epithelial", 1.0, 0.30, {"FABP6": 1, "MEP1B": 1, "RBP2": 1, "DEFA5": 1, "DEFA6": 1, "ITLN2": 1}),  # small int.
    ("epithelial", 1.0, 0.30, {"GKN1": 1, "ATP4B": 1, "CHST4": 1, "GHRL": 1}),               # stomach
    ("epithelial", 1.0, 0.30, {"SLC22A6": 1, "SLC22A12": 1, "CLTRN": 1, "AQP2": 1, "FXYD4": 1, "CLDN19": 1}),  # kidney
    ("epithelial", 1.0, 0.30, {"UPK1A": 1, "UPK3B": 1}),                                     # urothelium
    ("epithelial", 1.0, 0.30, {"KLK3": 1, "KLK2": 1, "ACP3": 1}),                            # prostate
    ("epithelial", 1.0, 0.30, {"KRTAP1-1": 1, "LCE2B": 1, "KPRP": 1, "LIPN": 1, "IGFL1": 1}),  # squamous
    ("epithelial", 1.0, 0.30, {"MUC7": 1, "SMR3B": 1, "PRB3": 1, "CA6": 1}),                 # salivary/oral
    ("epithelial", 1.0, 0.30, {"LALBA": 1, "BTN1A1": 1}),                                    # breast luminal
    ("epithelial", 1.0, 0.30, {"OVGP1": 1, "PAEP": 1, "MMP26": 1}),                          # female tract
    ("endothelial", 1.2, 0.30, {"CD300LG": 1, "MMRN1": 1, "SELE": 1, "FABP4": 0.7}),
    ("lymphoid", 1.2, 0.30, {"MS4A1": 1, "FCRL1": 1, "VPREB3": 1}),                          # B
    ("lymphoid", 1.2, 0.25, {"TRAF1": 1.5, "TRBV6-6": 1, "TRBV6-5": 0.7, "TRAV13-1": 0.7, "PTCRA": 1,
                             "CD177": -0.5, "FPR2": -0.5, "TREM2": -0.5}),                   # T
    ("lymphoid", 1.2, 0.30, {"NCR1": 1, "SH2D1B": 1, "FGFBP2": 1}),                          # NK
    ("myeloid", 1.2, 0.30, {"CD177": 1, "FPR2": 1, "DEFA4": 1, "DEFA3": 1, "DEFA1B": 1, "LILRA5": 1}),  # granulocyte
    ("myeloid", 1.2, 0.30, {"TREM2": 1, "LILRA5": 1, "FPR2": 1, "P2RY12": 0.5}),             # mono/macrophage
    ("myeloid", 1.2, 0.30, {"GYPB": 1, "SLC4A1": 1}),                                        # erythroid progenitor
    ("mesenchymal", 1.2, 0.30, {"CCL11": 1, "LRRC15": 1, "VEGFD": 1}),                       # fibroblast
    ("mesenchymal", 1.2, 0.40, {"KCNMB1": 1}),                                               # smooth muscle
    ("mesenchymal", 1.2, 0.40, {"FABP4": 1.5, "CD300LG": -0.5, "MMRN1": -0.5, "SELE": -0.5}),  # adipocyte
    ("mesenchymal", 1.2, 0.30, {"IBSP": 1, "MEPE": 1, "MMP13": 1}),                          # osteoblast
    ("neural", 1.3, 0.30, {"OPALIN": 1, "MOG": 1, "ST18": 1}),                               # oligodendrocyte
    ("neural", 1.3, 0.35, {"GRIP1": 1, "PCDH15": 1}),                                        # neuron
    ("endocrine", 1.3, 0.30, {"INS": 1, "SLC30A8": 1, "PPY": 1}),                            # islet
    ("endocrine", 1.3, 0.30, {"PYY": 1, "INSL5": 1}),                                        # enteroendocrine
    ("striated_muscle", 1.3, 0.30, {"MYBPC3": 1, "TECRL": 1, "TNNT2": 1}),                   # cardiomyocyte
    ("striated_muscle", 1.3, 0.30, {"MYL1": 1, "MYH2": 1, "MYOG": 1}),                       # skeletal muscle
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    F, C = len(features), len(classes)
    groups = [g for g in GROUPS if any(k in idx for k in g[3])]
    H = len(groups)
    W1 = np.zeros((H, F)); b1 = np.zeros(H); W2 = np.zeros((C, H))
    for h, (cls, out_w, thr, genes) in enumerate(groups):
        present = {k: w for k, w in genes.items() if k in idx}
        n = sum(w for w in present.values() if w > 0)
        bias = -thr
        for g, w in present.items():
            p1, med = STATS[g]
            denom = max(med - p1, 0.2)
            # normalized hypomethylation d = (med - x) / denom, averaged over positive markers
            W1[h, idx[g]] = -w / (denom * n)
            bias += w * med / (denom * n)
        b1[h] = bias
        W2[cidx[cls], h] = out_w
    W0 = np.zeros((C, F))
    b = np.zeros(C)
    b[cidx["epithelial"]] = 0.02  # fallback: epithelium has the most cell types not covered by the panel
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
