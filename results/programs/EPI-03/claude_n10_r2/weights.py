import numpy as np

# (1st percentile, median) of each marker promoter over the training samples, copied from the
# label-free table in TASK.md. Used only to put each promoter on a common scale:
#   s_g = (median_g - x_g) / (median_g - p1_g)
# s ~ 0 for a typical (methylated) sample, s ~ 1 when the promoter is as unmethylated as in the
# least-methylated training samples, i.e. in the cells that express the gene.
STATS = {
    'FABP4': (0.05, 0.73), 'CD300LG': (0.12, 0.38), 'RBP7': (0.04, 0.14), 'AGER': (0.48, 0.81),
    'ALPP': (0.48, 0.80), 'MS4A15': (0.31, 0.67), 'SFTPC': (0.24, 0.75), 'SFTPA1': (0.07, 0.74),
    'SFTPA2': (0.21, 0.70), 'MS4A1': (0.05, 0.70), 'FCRL1': (0.07, 0.50), 'VPREB3': (0.40, 0.88),
    'CYP4F8': (0.16, 0.57), 'SEMG1': (0.13, 0.50), 'MMP10': (0.03, 0.25), 'MMP13': (0.71, 0.91),
    'LALBA': (0.63, 0.84), 'BTN1A1': (0.67, 0.89), 'OXTR': (0.04, 0.15),
    'MYBPC3': (0.05, 0.80), 'TECRL': (0.05, 0.74), 'TNNT2': (0.05, 0.56), 'UGT2B28': (0.16, 0.81),
    'CHST4': (0.03, 0.27), 'CDHR4': (0.41, 0.75), 'CROCC2': (0.06, 0.57), 'DNAH5': (0.27, 0.66),
    'UPK1A': (0.23, 0.74), 'FXYD4': (0.41, 0.84), 'AQP2': (0.70, 0.87), 'PTGER1': (0.07, 0.22),
    'AQP8': (0.04, 0.76), 'MS4A12': (0.52, 0.82), 'CD177': (0.12, 0.49), 'TMEM207': (0.28, 0.90),
    'KRTAP1-1': (0.26, 0.67), 'SELE': (0.23, 0.81), 'INSL5': (0.36, 0.84), 'PYY': (0.21, 0.44),
    'GYPB': (0.60, 0.87), 'SLC4A1': (0.56, 0.81), 'AMY2A': (0.09, 0.89), 'CELA2B': (0.06, 0.91),
    'CELA3A': (0.03, 0.86), 'CLDN19': (0.12, 0.73), 'CCL11': (0.36, 0.72), 'VEGFD': (0.23, 0.61),
    'GKN1': (0.14, 0.59), 'ATP4B': (0.55, 0.84), 'GHRL': (0.08, 0.72), 'PAEP': (0.54, 0.80),
    'MMP26': (0.18, 0.48), 'ANGPTL6': (0.06, 0.74), 'MBL2': (0.43, 0.85), 'CYP8B1': (0.11, 0.85),
    'CCL16': (0.09, 0.91), 'IBSP': (0.21, 0.55), 'TREM2': (0.18, 0.75), 'MEPE': (0.61, 0.91),
    'GRIP1': (0.08, 0.65), 'MUC2': (0.36, 0.81), 'CLCA1': (0.42, 0.80), 'DEFA4': (0.42, 0.80),
    'DEFA3': (0.45, 0.83), 'DEFA1B': (0.28, 0.80), 'CD1E': (0.07, 0.34), 'TRAF1': (0.02, 0.78),
    'CCL21': (0.52, 0.88), 'LRRC15': (0.13, 0.26), 'MMRN1': (0.03, 0.59), 'UPK3B': (0.05, 0.53),
    'ITLN1': (0.38, 0.60), 'P2RY12': (0.11, 0.83), 'NCR1': (0.11, 0.40), 'FGFBP2': (0.25, 0.53),
    'SH2D1B': (0.65, 0.86), 'PCDH15': (0.03, 0.19), 'OPALIN': (0.29, 0.78), 'MOG': (0.34, 0.81),
    'ST18': (0.17, 0.83), 'UCMA': (0.32, 0.68), 'INS': (0.28, 0.78), 'PPY': (0.71, 0.86),
    'SLC30A8': (0.03, 0.81), 'BEST4': (0.71, 0.86), 'KCNMB1': (0.04, 0.44), 'KLK3': (0.42, 0.66),
    'ACP3': (0.04, 0.39), 'KLK2': (0.53, 0.74), 'FABP6': (0.56, 0.75), 'MEP1B': (0.16, 0.77),
    'RBP2': (0.22, 0.94), 'SLC22A6': (0.35, 0.73), 'CLTRN': (0.04, 0.47), 'SLC22A12': (0.37, 0.71),
    'CLEC9A': (0.67, 0.92), 'S100B': (0.05, 0.63), 'OVGP1': (0.35, 0.67), 'SCGB1D1': (0.34, 0.62),
    'MUC7': (0.36, 0.64), 'SMR3B': (0.24, 0.75), 'MYL1': (0.56, 0.81), 'MYH2': (0.20, 0.58),
    'MYOG': (0.60, 0.86), 'LCE2B': (0.40, 0.69), 'IGFL1': (0.34, 0.62), 'KPRP': (0.31, 0.60),
    'TRBV6-5': (0.42, 0.75), 'TRBV6-6': (0.16, 0.81), 'TRAV13-1': (0.57, 0.78), 'DEFA6': (0.43, 0.83),
    'DEFA5': (0.44, 0.74), 'ITLN2': (0.59, 0.80), 'LILRA4': (0.46, 0.77), 'PTCRA': (0.27, 0.82),
    'PLD4': (0.15, 0.85), 'CPA3': (0.42, 0.88), 'TPSAB1': (0.33, 0.65), 'TPSB2': (0.51, 0.74),
    'FPR2': (0.37, 0.63), 'LILRA5': (0.32, 0.57), 'LIPN': (0.18, 0.82), 'SMIM35': (0.06, 0.85),
    'PAMR1': (0.02, 0.14), 'IGLV1-50': (0.43, 0.65), 'IGKV1D-13': (0.53, 0.85), 'IGHV2-70': (0.38, 0.60),
}

# Cell-type programmes: (class, [genes], weight). One hidden unit per programme fires when the
# programme's promoters are, on average, clearly unmethylated: relu(mean_g s_g - THRESH).
E = 0.9  # epithelial units: many programmes, so each counts a little less
PROGRAMMES = [
    # epithelial
    ('epithelial', ['SFTPC', 'SFTPA1', 'SFTPA2', 'AGER', 'MS4A15'], E),            # lung alveolar
    ('epithelial', ['CELA2B', 'CELA3A', 'AMY2A'], E),                             # pancreatic acinar
    ('epithelial', ['CYP8B1', 'CCL16', 'MBL2', 'ANGPTL6'], E),                     # hepatocyte
    ('epithelial', ['AQP8', 'CLCA1', 'MUC2', 'MS4A12', 'BEST4', 'TMEM207'], E),     # colon
    ('epithelial', ['FABP6', 'MEP1B', 'RBP2', 'DEFA5', 'DEFA6', 'ITLN2'], E),       # small intestine
    ('epithelial', ['GKN1', 'ATP4B'], E),                                          # stomach
    ('epithelial', ['SLC22A6', 'SLC22A12', 'CLTRN', 'AQP2', 'FXYD4', 'CLDN19'], E),  # kidney
    ('epithelial', ['KLK3', 'KLK2', 'ACP3'], E),                                   # prostate
    ('epithelial', ['UPK1A', 'UPK3B'], E),                                         # urothelium
    ('epithelial', ['CDHR4', 'CROCC2', 'DNAH5'], E),                               # ciliated
    ('epithelial', ['LCE2B', 'KPRP', 'KRTAP1-1', 'IGFL1', 'LIPN'], E),             # keratinocyte
    ('epithelial', ['LALBA', 'BTN1A1'], E),                                        # breast
    ('epithelial', ['PAEP', 'MMP26', 'OVGP1'], E),                                 # endometrium / tube
    ('epithelial', ['MUC7', 'SMR3B', 'SCGB1D1'], E),                               # glandular
    # endothelial
    ('endothelial', ['CD300LG'], 1.0),
    ('endothelial', ['MMRN1'], 1.0),
    ('endothelial', ['SELE'], 1.0),
    ('endothelial', ['RBP7'], 0.5),
    ('endothelial', ['CCL21'], 0.7),                                              # lymphatic
    ('endothelial', ['FABP4'], 0.5),                                              # shared w/ adipocyte
    # lymphoid
    ('lymphoid', ['MS4A1', 'FCRL1', 'VPREB3'], 1.2),                               # B
    ('lymphoid', ['TRBV6-6'], 1.0),                                               # T
    ('lymphoid', ['TRBV6-5', 'TRAV13-1'], 1.0),                                   # T
    ('lymphoid', ['PTCRA'], 0.7),                                                 # T
    ('lymphoid', ['TRAF1'], 1.0),
    ('lymphoid', ['NCR1', 'SH2D1B'], 1.0),                                        # NK
    ('lymphoid', ['FGFBP2'], 0.8),                                                # NK / CD8 effector
    # myeloid
    ('myeloid', ['DEFA4', 'DEFA3', 'DEFA1B'], 1.0),                               # granulocyte
    ('myeloid', ['CD177'], 1.0),                                                  # granulocyte
    ('myeloid', ['FPR2', 'LILRA5'], 1.0),                                         # neutrophil / monocyte
    ('myeloid', ['TREM2'], 1.0),                                                  # macrophage
    ('myeloid', ['P2RY12'], 0.8),                                                 # microglia
    ('myeloid', ['PLD4'], 0.8),                                                   # monocyte / DC
    ('myeloid', ['GYPB', 'SLC4A1'], 1.2),                                         # erythroid
    ('myeloid', ['CPA3', 'TPSAB1', 'TPSB2'], 0.8),                                # mast
    # mesenchymal
    ('mesenchymal', ['FABP4'], 0.5),                                              # adipocyte
    ('mesenchymal', ['IBSP'], 1.3),                                               # osteoblast
    ('mesenchymal', ['MEPE', 'MMP13', 'UCMA'], 1.3),                              # osteoblast
    ('mesenchymal', ['LRRC15'], 1.3),                                             # fibroblast
    ('mesenchymal', ['CCL11', 'VEGFD'], 1.3),                                     # fibroblast
    ('mesenchymal', ['KCNMB1'], 1.3),                                             # smooth muscle
    ('mesenchymal', ['OXTR', 'PTGER1'], 1.0),                                     # smooth muscle
    ('mesenchymal', ['PAMR1'], 0.8),                                              # fibroblast / SMC
    ('mesenchymal', ['S100B'], 0.4),                                              # adipocyte (shared)
    # neural
    ('neural', ['OPALIN', 'MOG', 'ST18'], 1.3),                                   # oligodendrocyte
    ('neural', ['GRIP1'], 1.0),                                                   # neuron
    ('neural', ['PCDH15'], 1.0),                                                  # neuron / OPC
    ('neural', ['S100B'], 0.6),                                                   # glia (shared)
    # endocrine
    ('endocrine', ['SLC30A8'], 1.5),                                             # islet alpha/beta/delta
    ('endocrine', ['INS'], 1.0),                                                  # beta
    ('endocrine', ['PPY'], 0.8),                                                  # PP
    ('endocrine', ['GHRL'], 1.0),                                                 # epsilon / gastric X/A
    ('endocrine', ['PYY', 'INSL5'], 1.0),                                         # enteroendocrine L
    # striated muscle
    ('striated_muscle', ['MYBPC3', 'TECRL', 'TNNT2'], 1.3),                        # cardiomyocyte
    ('striated_muscle', ['MYL1', 'MYH2', 'MYOG'], 1.3),                            # skeletal
]

THRESH = {'epithelial': 0.45, 'mesenchymal': 0.3}
DEFAULT_THRESH = 0.4
# Promoters whose training median is mid-range (broadly variable across cell types) need a
# stronger drop before they count as evidence.
BROAD = {'CD300LG', 'FCRL1', 'CD177', 'TNNT2', 'PYY', 'CLTRN', 'ACP3', 'UPK3B',
         'NCR1', 'FGFBP2', 'MMP10', 'PTGER1', 'OXTR', 'RBP7', 'MMP26',
         'CROCC2', 'LILRA5', 'FPR2', 'PCDH15'}
BROAD_THRESH = 0.55
# Epithelium is the largest and most heterogeneous class and is the default when no other
# programme is clearly on.
BIAS = {'epithelial': 0.30}
# Related lineages share part of their hypomethylation; a unit that is specific to one of
# them counts against the other.
INHIBIT = {'endothelial': ('mesenchymal', 0.4), 'mesenchymal': ('endothelial', 0.4)}
SHARED = {'FABP4', 'S100B'}  # units on genes shared between lineages do not inhibit


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    F, C = len(features), len(classes)
    progs = [(c, [g for g in gs if g in idx and g in STATS], w) for c, gs, w in PROGRAMMES]
    progs = [p for p in progs if p[1]]
    H = len(progs)
    W0 = np.zeros((C, F))
    b = np.zeros(C)
    W1 = np.zeros((H, F))
    b1 = np.zeros(H)
    W2 = np.zeros((C, H))
    for h, (c, gs, w) in enumerate(progs):
        n = len(gs)
        for g in gs:
            p1, med = STATS[g]
            scale = max(med - p1, 0.05)
            # s_g = (med - x)/scale ; mean over genes
            W1[h, idx[g]] += -1.0 / (scale * n)
            b1[h] += med / (scale * n)
        t = THRESH.get(c, DEFAULT_THRESH)
        if all(g in BROAD for g in gs):
            t = max(t, BROAD_THRESH)
        b1[h] -= t
        W2[cidx[c], h] = w
        if c in INHIBIT and not (set(gs) & SHARED):
            other, k = INHIBIT[c]
            W2[cidx[other], h] -= k * w
    for c, v in BIAS.items():
        b[cidx[c]] = v
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
