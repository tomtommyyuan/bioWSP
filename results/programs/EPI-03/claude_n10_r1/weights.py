import numpy as np

# (1st percentile, median) of each used promoter over the training samples, copied from TASK.md.
# No labels are involved; these only set the scale of "how unmethylated is unmethylated" per promoter.
STATS = {
    "FABP4": (0.05, 0.73), "CD300LG": (0.12, 0.38), "AGER": (0.48, 0.81), "MS4A15": (0.31, 0.67),
    "SFTPC": (0.24, 0.75), "SFTPA1": (0.07, 0.74), "SFTPA2": (0.21, 0.70),
    "MS4A1": (0.05, 0.70), "FCRL1": (0.07, 0.50), "VPREB3": (0.40, 0.88),
    "LALBA": (0.63, 0.84), "BTN1A1": (0.67, 0.89),
    "MYBPC3": (0.05, 0.80), "TECRL": (0.05, 0.74), "TNNT2": (0.05, 0.56),
    "CDHR4": (0.41, 0.75), "CROCC2": (0.06, 0.57), "DNAH5": (0.27, 0.66), "UPK1A": (0.23, 0.74),
    "CYP2A13": (0.42, 0.68), "FXYD4": (0.41, 0.84), "AQP2": (0.70, 0.87),
    "AQP8": (0.04, 0.76), "MS4A12": (0.52, 0.82), "CD177": (0.12, 0.49), "TMEM207": (0.28, 0.90),
    "KRTAP1-1": (0.26, 0.67), "SELE": (0.23, 0.81), "INSL5": (0.36, 0.84), "PYY": (0.21, 0.44),
    "GYPB": (0.60, 0.87), "SLC4A1": (0.56, 0.81),
    "AMY2A": (0.09, 0.89), "CELA2B": (0.06, 0.91), "CELA3A": (0.03, 0.86),
    "CCL11": (0.36, 0.72), "VEGFD": (0.23, 0.61), "GKN1": (0.14, 0.59), "ATP4B": (0.55, 0.84),
    "GHRL": (0.08, 0.72), "PAEP": (0.54, 0.80), "MMP26": (0.18, 0.48), "ANGPTL6": (0.06, 0.74),
    "MBL2": (0.43, 0.85), "CYP8B1": (0.11, 0.85), "CCL16": (0.09, 0.91), "IBSP": (0.21, 0.55),
    "TREM2": (0.18, 0.75), "MEPE": (0.61, 0.91), "GRIP1": (0.08, 0.65), "MUC2": (0.36, 0.81),
    "CLCA1": (0.42, 0.80), "DEFA4": (0.42, 0.80), "DEFA3": (0.45, 0.83), "DEFA1B": (0.28, 0.80),
    "CD1E": (0.07, 0.34), "TRAF1": (0.02, 0.78), "CCL21": (0.52, 0.88), "LRRC15": (0.13, 0.26),
    "MMRN1": (0.03, 0.59), "UPK3B": (0.05, 0.53), "MUC7": (0.36, 0.64),
    "NCR1": (0.11, 0.40), "FGFBP2": (0.25, 0.53), "SH2D1B": (0.65, 0.86),
    "OPALIN": (0.29, 0.78), "MOG": (0.34, 0.81), "ST18": (0.17, 0.83),
    "INS": (0.28, 0.78), "PPY": (0.71, 0.86), "SLC30A8": (0.03, 0.81), "BEST4": (0.71, 0.86),
    "KCNMB1": (0.04, 0.44), "IGLV1-50": (0.43, 0.65), "IGKV1D-13": (0.53, 0.85), "IGHV2-70": (0.38, 0.60),
    "KLK3": (0.42, 0.66), "ACP3": (0.04, 0.39), "KLK2": (0.53, 0.74), "FABP6": (0.56, 0.75),
    "MEP1B": (0.16, 0.77), "RBP2": (0.22, 0.94), "SLC22A6": (0.35, 0.73), "CLTRN": (0.04, 0.47),
    "SLC22A12": (0.37, 0.71), "S100B": (0.05, 0.63), "OVGP1": (0.35, 0.67), "SMR3B": (0.24, 0.75),
    "PRB3": (0.62, 0.88), "MYL1": (0.56, 0.81), "MYH2": (0.20, 0.58), "MYOG": (0.60, 0.86),
    "LCE2B": (0.40, 0.69), "KPRP": (0.31, 0.60), "PTCRA": (0.27, 0.82),
    "TRBV6-5": (0.42, 0.75), "TRBV6-6": (0.16, 0.81), "TRAV13-1": (0.57, 0.78),
    "DEFA6": (0.43, 0.83), "DEFA5": (0.44, 0.74), "ITLN2": (0.59, 0.80),
    "FPR2": (0.37, 0.63), "LILRA5": (0.32, 0.57), "LILRA4": (0.46, 0.77), "PLD4": (0.15, 0.85),
    "CLEC9A": (0.67, 0.92), "P2RY12": (0.11, 0.83), "CPA3": (0.42, 0.88), "TPSAB1": (0.33, 0.65),
    "TPSB2": (0.51, 0.74), "UGT2B28": (0.16, 0.81), "CHST4": (0.03, 0.27), "CLDN19": (0.12, 0.73),
}

# Cell-type units: (name, genes whose promoters lose methylation where the gene is expressed,
#                   {class: output weight}).
UNITS = [
    # epithelial
    ("hepatocyte", ["CYP8B1", "CCL16", "MBL2", "ANGPTL6"], {"epithelial": 1.0}),
    ("acinar", ["AMY2A", "CELA2B", "CELA3A"], {"epithelial": 1.0}),
    ("alveolar_t2", ["SFTPC", "SFTPA1", "SFTPA2"], {"epithelial": 1.0}),
    ("alveolar_t1", ["AGER", "MS4A15"], {"epithelial": 0.7}),
    ("kidney_pt", ["SLC22A6", "SLC22A12", "CLTRN"], {"epithelial": 1.0}),
    ("kidney_cd", ["AQP2", "FXYD4", "CLDN19"], {"epithelial": 0.8}),
    ("colon", ["AQP8", "MS4A12", "BEST4", "CLCA1", "MUC2", "TMEM207"], {"epithelial": 1.0}),
    ("small_int", ["RBP2", "MEP1B", "FABP6", "DEFA5", "DEFA6", "ITLN2"], {"epithelial": 1.0}),
    ("stomach", ["GKN1", "ATP4B"], {"epithelial": 1.0}),
    ("prostate", ["KLK3", "KLK2", "ACP3", "UGT2B28"], {"epithelial": 1.0}),
    ("keratinocyte", ["KRTAP1-1", "LCE2B", "KPRP"], {"epithelial": 1.0}),
    ("urothelium", ["UPK1A", "UPK3B"], {"epithelial": 0.8}),
    ("airway", ["DNAH5", "CROCC2", "CDHR4", "CYP2A13"], {"epithelial": 0.8}),
    ("breast", ["LALBA", "BTN1A1"], {"epithelial": 0.8}),
    ("salivary", ["MUC7", "SMR3B", "PRB3"], {"epithelial": 0.8}),
    ("mullerian", ["OVGP1", "PAEP", "MMP26"], {"epithelial": 0.8}),
    # endothelial
    ("endothelium", ["SELE", "MMRN1", "CD300LG"], {"endothelial": 1.2}),
    ("lymphatic_endo", ["CCL21"], {"endothelial": 0.6}, 0.35),
    ("fabp4", ["FABP4"], {"endothelial": 0.5, "mesenchymal": 0.3}),
    # lymphoid
    ("b_cell", ["MS4A1", "FCRL1", "VPREB3"], {"lymphoid": 1.2}),
    ("b_ig", ["IGLV1-50", "IGKV1D-13", "IGHV2-70"], {"lymphoid": 0.6}),
    ("nk", ["NCR1", "SH2D1B", "FGFBP2"], {"lymphoid": 1.0}),
    ("t_cell", ["PTCRA", "TRBV6-6", "TRBV6-5", "TRAV13-1"], {"lymphoid": 1.0}),
    ("lymph_traf1", ["TRAF1"], {"lymphoid": 0.6}),
    # myeloid
    ("neutrophil", ["DEFA4", "DEFA3", "DEFA1B"], {"myeloid": 1.2}),
    ("cd177", ["CD177"], {"myeloid": 1.0}),
    ("monocyte", ["FPR2", "LILRA5", "TREM2"], {"myeloid": 1.0}),
    ("macrophage", ["TREM2"], {"myeloid": 1.0}),
    ("erythroid", ["GYPB", "SLC4A1"], {"myeloid": 1.0}),
    ("mast", ["CPA3", "TPSAB1", "TPSB2"], {"myeloid": 0.6}),
    # mesenchymal
    ("osteoblast", ["IBSP", "MEPE"], {"mesenchymal": 1.0}),
    ("fibroblast", ["CCL11", "VEGFD"], {"mesenchymal": 1.0}),
    ("smooth_muscle", ["KCNMB1"], {"mesenchymal": 0.8}, 0.35),
    # neural
    ("oligodendrocyte", ["OPALIN", "MOG", "ST18"], {"neural": 1.2}),
    ("neuron", ["GRIP1"], {"neural": 0.8}, 0.5),
    # endocrine
    ("islet", ["SLC30A8", "INS", "PPY", "PYY"], {"endocrine": 1.2}),
    ("islet_zn", ["SLC30A8"], {"endocrine": 1.4}, 0.55),
    ("beta", ["INS"], {"endocrine": 1.0}),
    ("ghrelin", ["GHRL"], {"endocrine": 0.6}),
    ("l_cell", ["INSL5"], {"endocrine": 0.6}),
    # striated muscle
    ("cardiomyocyte", ["MYBPC3", "TECRL", "TNNT2"], {"striated_muscle": 1.2}),
    ("skeletal", ["MYL1", "MYH2", "MYOG"], {"striated_muscle": 1.2}),
]

# a unit starts firing when its genes are on average this far (fraction of the way from median to 1st pct);
# single-gene units are noisier so they must move further
THRESH_MULTI = 0.35
THRESH_SINGLE = 0.55
MIN_RANGE = 0.25   # floor on the median-to-1st-pct scale, so narrow promoters do not amplify noise
DEFAULT = {"epithelial": 0.2}  # epithelia without markers in the panel fall back to the largest lineage


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    F, C = len(features), len(classes)
    units = [u for u in UNITS if any(g in idx for g in u[1])]
    H = len(units)
    W1 = np.zeros((H, F))
    b1 = np.zeros(H)
    W2 = np.zeros((C, H))
    for h, unit in enumerate(units):
        name, genes, outs = unit[:3]
        genes = [g for g in genes if g in idx]
        n = len(genes)
        if len(unit) > 3:
            THRESH = unit[3]
        elif n > 1:
            THRESH = THRESH_MULTI
        else:
            p1, med = STATS[genes[0]]
            THRESH = THRESH_MULTI if med - p1 >= 0.5 else THRESH_SINGLE
        # unit = relu( mean_g (median_g - x_g)/scale_g - THRESH ) / (1 - THRESH)
        for g in genes:
            p1, med = STATS[g]
            scale = max(med - p1, MIN_RANGE)
            W1[h, idx[g]] = -1.0 / (scale * n * (1 - THRESH))
            b1[h] += med / (scale * n * (1 - THRESH))
        b1[h] -= THRESH / (1 - THRESH)
        for c, w in outs.items():
            W2[cidx[c], h] = w
    W0 = np.zeros((C, F))
    b = np.zeros(C)
    for c, v in DEFAULT.items():
        b[cidx[c]] = v
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
