"""Hand-written lineage classifier from promoter methylation.

Idea: a CpG-poor promoter of a cell-type-specific gene is methylated in cells that do not use the gene and
loses its methylation in the cells that express it. For every marker gene we measure how far a sample has
moved from the cohort median ("off" state) toward the cohort 1st percentile ("on" state, set by the
expressing cells), using the label-free summary numbers printed in TASK.md:

    z_g = (median_g - x_g) / max(median_g - p1_g, 0.2)          (0 = typical, ~1 = as low as any sample)

Each hidden unit is one cell-type program: the mean z over a small set of co-expressed marker genes, minus a
margin, through a ReLU.  Requiring several genes of a program to be unmethylated together makes a unit robust
to a single noisy or wrongly chosen promoter.  W2 sends each program to its lineage (and a little
negative evidence to lineages it is easily confused with).  Epithelium, the most frequent and most
heterogeneous lineage, is the default through its bias; every other lineage must be called by positive
evidence of its own marker program.  No number here was fitted to data.
"""
import numpy as np

# (1st percentile, median) over the training samples, copied from the TASK.md table (label-free).
STATS = {
    'FABP4': (0.05, 0.73), 'CD300LG': (0.12, 0.38), 'RBP7': (0.04, 0.14), 'AGER': (0.48, 0.81),
    'MS4A15': (0.31, 0.67), 'SFTPC': (0.24, 0.75), 'SFTPA1': (0.07, 0.74), 'SFTPA2': (0.21, 0.70),
    'MS4A1': (0.05, 0.70), 'FCRL1': (0.07, 0.50), 'VPREB3': (0.40, 0.88),
    'MYBPC3': (0.05, 0.80), 'TECRL': (0.05, 0.74), 'TNNT2': (0.05, 0.56),
    'CDHR4': (0.41, 0.75), 'CROCC2': (0.06, 0.57), 'DNAH5': (0.27, 0.66), 'CYP2A13': (0.42, 0.68),
    'UPK1A': (0.23, 0.74), 'FXYD4': (0.41, 0.84), 'AQP2': (0.70, 0.87),
    'AQP8': (0.04, 0.76), 'MS4A12': (0.52, 0.82), 'CD177': (0.12, 0.49), 'TMEM207': (0.28, 0.90),
    'KRTAP1-1': (0.26, 0.67), 'SELE': (0.23, 0.81),
    'INSL5': (0.36, 0.84), 'PYY': (0.21, 0.44), 'GYPB': (0.60, 0.87), 'SLC4A1': (0.56, 0.81),
    'OR14I1': (0.45, 0.71), 'MCHR2': (0.09, 0.16),
    'AMY2A': (0.09, 0.89), 'CELA2B': (0.06, 0.91), 'CELA3A': (0.03, 0.86),
    'CLDN19': (0.12, 0.73), 'CCL11': (0.36, 0.72), 'VEGFD': (0.23, 0.61),
    'GKN1': (0.14, 0.59), 'ATP4B': (0.55, 0.84), 'GHRL': (0.08, 0.72), 'PAEP': (0.54, 0.80),
    'MMP26': (0.18, 0.48), 'ANGPTL6': (0.06, 0.74), 'MBL2': (0.43, 0.85), 'CYP8B1': (0.11, 0.85),
    'CCL16': (0.09, 0.91), 'IBSP': (0.21, 0.55), 'TREM2': (0.18, 0.75), 'MEPE': (0.61, 0.91),
    'GRIP1': (0.08, 0.65), 'MUC2': (0.36, 0.81), 'CLCA1': (0.42, 0.80),
    'DEFA4': (0.42, 0.80), 'DEFA3': (0.45, 0.83), 'DEFA1B': (0.28, 0.80), 'CD1E': (0.07, 0.34),
    'TRAF1': (0.02, 0.78), 'LRRC15': (0.13, 0.26), 'MMRN1': (0.03, 0.59), 'CCL21': (0.52, 0.88),
    'UPK3B': (0.05, 0.53), 'P2RY12': (0.11, 0.83), 'MUC7': (0.36, 0.64),
    'NCR1': (0.11, 0.40), 'FGFBP2': (0.25, 0.53), 'SH2D1B': (0.65, 0.86),
    'PCDH15': (0.03, 0.19), 'OPALIN': (0.29, 0.78), 'MOG': (0.34, 0.81), 'ST18': (0.17, 0.83),
    'UCMA': (0.32, 0.68), 'INS': (0.28, 0.78), 'PPY': (0.71, 0.86), 'SLC30A8': (0.03, 0.81),
    'KCNMB1': (0.04, 0.44), 'KLK3': (0.42, 0.66), 'ACP3': (0.04, 0.39), 'KLK2': (0.53, 0.74),
    'FABP6': (0.56, 0.75), 'MEP1B': (0.16, 0.77), 'RBP2': (0.22, 0.94),
    'SLC22A6': (0.35, 0.73), 'CLTRN': (0.04, 0.47), 'SLC22A12': (0.37, 0.71),
    'S100B': (0.05, 0.63), 'OVGP1': (0.35, 0.67), 'OBP2A': (0.33, 0.71), 'SCGB1D1': (0.34, 0.62),
    'CA6': (0.68, 0.93), 'SMR3B': (0.24, 0.75), 'PRB3': (0.62, 0.88),
    'MYL1': (0.56, 0.81), 'MYH2': (0.20, 0.58), 'MYOG': (0.60, 0.86),
    'LCE2B': (0.40, 0.69), 'IGFL1': (0.34, 0.62), 'KPRP': (0.31, 0.60), 'LIPN': (0.18, 0.82),
    'TRBV6-5': (0.42, 0.75), 'TRBV6-6': (0.16, 0.81), 'TRAV13-1': (0.57, 0.78),
    'DEFA6': (0.43, 0.83), 'DEFA5': (0.44, 0.74), 'ITLN2': (0.59, 0.80),
    'LILRA4': (0.46, 0.77), 'PTCRA': (0.27, 0.82), 'PLD4': (0.15, 0.85),
    'CPA3': (0.42, 0.88), 'TPSAB1': (0.33, 0.65), 'TPSB2': (0.51, 0.74),
    'FPR2': (0.37, 0.63), 'LILRA5': (0.32, 0.57), 'LALBA': (0.63, 0.84), 'BTN1A1': (0.67, 0.89),
    'UGT2B28': (0.16, 0.81),
}

EPI, ENDO, LYM, MYE, MES, NEU, ENDC, MUS = range(8)

# (name, {gene: relative weight}, margin, {class: weight})
PROGRAMS = [
    # ---------------- epithelial programs (protect epithelium against false calls) ----------------
    ('lung_AT2', {'SFTPC': 1, 'SFTPA1': 1, 'SFTPA2': 1}, 0.30, {EPI: 2.0}),
    ('lung_AT1', {'AGER': 1, 'MS4A15': 1}, 0.35, {EPI: 1.5}),
    ('hepatocyte', {'CYP8B1': 1, 'CCL16': 1, 'ANGPTL6': 1, 'MBL2': 1}, 0.30, {EPI: 2.0}),
    ('acinar', {'AMY2A': 1, 'CELA2B': 1, 'CELA3A': 1}, 0.30, {EPI: 2.0}),
    ('colon', {'AQP8': 1, 'MS4A12': 1, 'MUC2': 1, 'CLCA1': 1}, 0.30, {EPI: 2.0}),
    ('small_int', {'RBP2': 1, 'MEP1B': 1, 'FABP6': 1, 'DEFA5': 0.5, 'DEFA6': 0.5, 'ITLN2': 0.5},
     0.30, {EPI: 2.0}),
    ('gastric', {'GKN1': 1, 'TMEM207': 1, 'ATP4B': 1}, 0.30, {EPI: 2.0}),
    ('kidney', {'SLC22A6': 1, 'SLC22A12': 1, 'CLTRN': 1, 'CLDN19': 1, 'AQP2': 0.5, 'FXYD4': 0.5},
     0.30, {EPI: 2.0}),
    ('urothelium', {'UPK1A': 1, 'UPK3B': 1}, 0.35, {EPI: 1.5}),
    ('prostate', {'KLK3': 1, 'ACP3': 1, 'KLK2': 1}, 0.30, {EPI: 2.0}),
    ('airway_ciliated', {'CROCC2': 1, 'DNAH5': 1, 'CDHR4': 1, 'CYP2A13': 0.5, 'SCGB1D1': 0.5},
     0.30, {EPI: 2.0}),
    ('keratinocyte', {'KRTAP1-1': 1, 'LCE2B': 1, 'KPRP': 1, 'IGFL1': 1, 'LIPN': 1}, 0.30, {EPI: 2.0}),
    ('breast', {'LALBA': 1, 'BTN1A1': 1, 'UGT2B28': 0.5}, 0.35, {EPI: 1.5}),
    ('salivary', {'MUC7': 1, 'SMR3B': 1, 'PRB3': 1, 'CA6': 1, 'OBP2A': 0.5}, 0.30, {EPI: 1.5}),
    ('mullerian', {'OVGP1': 1, 'PAEP': 1, 'MMP26': 1}, 0.35, {EPI: 1.5}),
    # ---------------- endothelial ----------------
    ('endothelium', {'FABP4': 1, 'CD300LG': 0.7, 'SELE': 1, 'MMRN1': 1, 'RBP7': 0.5, 'CCL21': 0.3},
     0.30, {ENDO: 5.0}),
    # ---------------- lymphoid ----------------
    ('B_cell', {'MS4A1': 1, 'FCRL1': 1, 'VPREB3': 1}, 0.30, {LYM: 5.0, MYE: -1.0}),
    ('T_cell', {'TRBV6-6': 1, 'TRBV6-5': 1, 'TRAV13-1': 0.7}, 0.30, {LYM: 5.0, MYE: -1.0}),
    ('NK_cytotoxic', {'NCR1': 1, 'FGFBP2': 1, 'SH2D1B': 1}, 0.35, {LYM: 5.0, MYE: -1.0}),
    # ---------------- shared haematopoietic ----------------
    ('immune_shared', {'TRAF1': 1, 'PLD4': 1, 'PTCRA': 1, 'CD1E': 0.5, 'LILRA4': 0.5}, 0.30,
     {LYM: 1.5, MYE: 1.5}),
    # ---------------- myeloid ----------------
    ('granulocyte', {'CD177': 1, 'DEFA1B': 1, 'DEFA3': 1, 'DEFA4': 1}, 0.30, {MYE: 5.0, LYM: -1.0}),
    ('mono_macro', {'FPR2': 1, 'LILRA5': 1, 'TREM2': 1, 'P2RY12': 0.5}, 0.30, {MYE: 5.0, LYM: -1.0}),
    ('erythroid', {'GYPB': 1, 'SLC4A1': 1}, 0.35, {MYE: 5.0}),
    ('mast_baso', {'CPA3': 1, 'TPSAB1': 1, 'TPSB2': 1}, 0.35, {MYE: 2.0}),
    # ---------------- mesenchymal ----------------
    ('fibroblast', {'CCL11': 1, 'VEGFD': 1, 'LRRC15': 0.7}, 0.30, {MES: 5.0}),
    ('smooth_muscle', {'KCNMB1': 1}, 0.45, {MES: 4.0}),
    ('osteoblast', {'IBSP': 1, 'MEPE': 1, 'UCMA': 1}, 0.30, {MES: 5.0}),
    # ---------------- neural ----------------
    ('oligodendrocyte', {'OPALIN': 1, 'MOG': 1, 'ST18': 1, 'S100B': 0.7}, 0.30, {NEU: 5.0, ENDC: -1.0}),
    ('neuron', {'GRIP1': 1, 'PCDH15': 1, 'OR14I1': 0.7, 'MCHR2': 0.5}, 0.30, {NEU: 5.0}),
    # ---------------- endocrine ----------------
    ('islet', {'SLC30A8': 1, 'INS': 1, 'PPY': 0.7, 'ST18': 0.5}, 0.30, {ENDC: 5.0, NEU: -1.0}),
    ('enteroendocrine', {'PYY': 1, 'INSL5': 1, 'GHRL': 0.7}, 0.35, {ENDC: 5.0}),
    # ---------------- striated muscle ----------------
    ('cardiomyocyte', {'MYBPC3': 1, 'TECRL': 1, 'TNNT2': 1}, 0.30, {MUS: 6.0}),
    ('skeletal_muscle', {'MYL1': 1, 'MYH2': 1, 'MYOG': 1, 'TECRL': 0.7}, 0.30, {MUS: 6.0}),
]

BIAS = {EPI: 0.7}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    nf, nc = len(features), len(classes)
    assert nc == 8
    H = len(PROGRAMS)
    W1 = np.zeros((H, nf))
    b1 = np.zeros(H)
    W2 = np.zeros((nc, H))
    for k, (name, genes, margin, outs) in enumerate(PROGRAMS):
        present = {g: w for g, w in genes.items() if g in idx and g in STATS}
        tot = sum(present.values())
        for g, w in present.items():
            p1, med = STATS[g]
            d = max(med - p1, 0.2)
            a = w / tot / d          # contribution of gene g to the mean z
            W1[k, idx[g]] = -a
            b1[k] += a * med
        b1[k] -= margin
        for c, w in outs.items():
            W2[c, k] = w
    b = np.zeros(nc)
    for c, v in BIAS.items():
        b[c] = v
    return {
        'W0': np.zeros((nc, nf)),
        'b': b,
        'W1': W1,
        'b1': b1,
        'W2': W2,
    }
