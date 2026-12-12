"""Handwritten lineage rules; no parameter is estimated from sample data."""

import numpy as np


# (training median, training first percentile), transcribed from TASK.md.
# These unlabeled summaries define a promoter-specific demethylation scale.
PROMOTERS = {
    'FABP4': (.73, .05), 'CD300LG': (.38, .12), 'RBP7': (.14, .04),
    'AGER': (.81, .48), 'ALPP': (.80, .48), 'MS4A15': (.67, .31),
    'SFTPC': (.75, .24), 'SFTPA1': (.74, .07), 'SFTPA2': (.70, .21),
    'NTSR2': (.20, .12), 'PAMR1': (.14, .02),
    'MS4A1': (.70, .05), 'FCRL1': (.50, .07), 'VPREB3': (.88, .40),
    'SEMG2': (.87, .57), 'CYP4F8': (.57, .16), 'SEMG1': (.50, .13),
    'LALBA': (.84, .63), 'BTN1A1': (.89, .67),
    'MYBPC3': (.80, .05), 'TECRL': (.74, .05), 'TNNT2': (.56, .05),
    'CHST4': (.27, .03), 'CDHR4': (.75, .41), 'CROCC2': (.57, .06),
    'DNAH5': (.66, .27), 'UPK1A': (.74, .23), 'FXYD4': (.84, .41),
    'AQP2': (.87, .70), 'AQP8': (.76, .04), 'MS4A12': (.82, .52),
    'CD177': (.49, .12), 'TMEM207': (.90, .28), 'SELE': (.81, .23),
    'INSL5': (.84, .36), 'PYY': (.44, .21),
    'GYPB': (.87, .60), 'SLC4A1': (.81, .56),
    'OR14I1': (.71, .45), 'MCHR2': (.16, .09),
    'AMY2A': (.89, .09), 'CELA2B': (.91, .06), 'CELA3A': (.86, .03),
    'CLDN19': (.73, .12), 'CCL11': (.72, .36), 'VEGFD': (.61, .23),
    'GKN1': (.59, .14), 'ATP4B': (.84, .55), 'GHRL': (.72, .08),
    'PAEP': (.80, .54), 'MMP26': (.48, .18),
    'MBL2': (.85, .43), 'CYP8B1': (.85, .11), 'CCL16': (.91, .09),
    'IBSP': (.55, .21), 'TREM2': (.75, .18), 'MEPE': (.91, .61),
    'GRIP1': (.65, .08), 'ZNF385D': (.08, .03),
    'MUC2': (.81, .36), 'CLCA1': (.80, .42),
    'DEFA4': (.80, .42), 'DEFA3': (.83, .45), 'DEFA1B': (.80, .28),
    'CD1E': (.34, .07), 'TRAF1': (.78, .02),
    'CCL21': (.88, .52), 'LRRC15': (.26, .13), 'MMRN1': (.59, .03),
    'UPK3B': (.53, .05), 'ITLN1': (.60, .38),
    'P2RY12': (.83, .11), 'SMIM35': (.85, .06), 'MUC7': (.64, .36),
    'RLBP1': (.78, .30), 'RGR': (.62, .06),
    'NCR1': (.40, .11), 'FGFBP2': (.53, .25), 'SH2D1B': (.86, .65),
    'OPALIN': (.78, .29), 'MOG': (.81, .34), 'ST18': (.83, .17),
    'INS': (.78, .28), 'PPY': (.86, .71), 'SLC30A8': (.81, .03),
    'KCNMB1': (.44, .04),
    'KLK3': (.66, .42), 'ACP3': (.39, .04), 'KLK2': (.74, .53),
    'FABP6': (.75, .56), 'MEP1B': (.77, .16), 'RBP2': (.94, .22),
    'SLC22A6': (.73, .35), 'CLTRN': (.47, .04), 'SLC22A12': (.71, .37),
    'S100B': (.63, .05), 'OVGP1': (.67, .35), 'OBP2A': (.71, .33),
    'SCGB1D1': (.62, .34), 'CA6': (.93, .68), 'SMR3B': (.75, .24),
    'PRB3': (.88, .62), 'MYL1': (.81, .56), 'MYH2': (.58, .20),
    'MYOG': (.86, .60),
    'LCE2B': (.69, .40), 'IGFL1': (.62, .34), 'KPRP': (.60, .31),
    'TRBV6-5': (.75, .42), 'TRBV6-6': (.81, .16), 'TRAV13-1': (.78, .57),
    'DEFA6': (.83, .43), 'DEFA5': (.74, .44), 'ITLN2': (.80, .59),
    'LILRA4': (.77, .46), 'PLD4': (.85, .15),
    'CPA3': (.88, .42), 'TPSAB1': (.65, .33), 'TPSB2': (.74, .51),
    'FPR2': (.63, .37), 'LILRA5': (.57, .32), 'LIPN': (.82, .18),
}


# Each row is a biological subtype, not a fitted cluster. A positive hinge
# permits alternative subtypes within a lineage without requiring them all.
# class, promoter weights, activation threshold, evidence strength
RULES = [
    ('epithelial', {'SFTPC': 1, 'SFTPA1': 1, 'SFTPA2': 1}, .20, 1.20),
    ('epithelial', {'AGER': 1, 'MS4A15': 1, 'ALPP': .5}, .25, .80),
    ('epithelial', {'CDHR4': 1, 'CROCC2': 1, 'DNAH5': 1}, .25, .85),
    ('epithelial', {'UPK1A': 1}, .30, .75),
    ('epithelial', {'AQP2': .5, 'FXYD4': 1}, .30, .65),
    ('epithelial', {'AQP8': 1, 'MS4A12': 1, 'TMEM207': .5}, .25, 1.00),
    ('epithelial', {'AMY2A': 1, 'CELA2B': 1, 'CELA3A': 1}, .20, 1.30),
    ('epithelial', {'MBL2': .5, 'CYP8B1': 1, 'CCL16': 1}, .20, 1.30),
    ('epithelial', {'SLC22A6': 1, 'CLTRN': 1, 'SLC22A12': 1}, .25, 1.10),
    ('epithelial', {'CLDN19': 1}, .35, .70),
    ('epithelial', {'MUC2': 1, 'CLCA1': 1}, .25, .85),
    ('epithelial', {'GKN1': 1, 'ATP4B': 1}, .25, .80),
    ('epithelial', {'FABP6': .5, 'MEP1B': 1, 'RBP2': 1}, .25, .85),
    ('epithelial', {'KLK3': 1, 'ACP3': 1, 'KLK2': 1}, .30, .75),
    ('epithelial', {'MUC7': 1, 'CA6': .5, 'SMR3B': 1, 'PRB3': .5}, .30, .65),
    ('epithelial', {'OVGP1': 1, 'PAEP': 1, 'MMP26': 1}, .30, .60),
    ('epithelial', {'SCGB1D1': 1, 'OBP2A': 1}, .30, .60),
    ('epithelial', {'DEFA6': 1, 'DEFA5': 1, 'ITLN2': .5}, .30, .65),
    ('epithelial', {'LCE2B': 1, 'IGFL1': 1, 'KPRP': 1, 'LIPN': 1}, .25, 1.10),
    ('epithelial', {'UPK3B': 1, 'ITLN1': .5}, .30, .60),
    ('epithelial', {'LALBA': 1, 'BTN1A1': 1}, .35, .50),
    ('epithelial', {'CYP4F8': 1, 'SEMG1': 1, 'SEMG2': .5}, .35, .45),
    ('endothelial', {'SELE': 1}, .20, 1.20),
    ('endothelial', {'MMRN1': 1}, .20, 1.20),
    ('endothelial', {'CD300LG': 1, 'RBP7': .5}, .10, 1.80),
    ('lymphoid', {'MS4A1': 1, 'FCRL1': 1, 'VPREB3': 1}, .20, 1.80),
    ('lymphoid', {'TRBV6-5': 1, 'TRBV6-6': 1, 'TRAV13-1': .5}, .10, 2.60),
    ('lymphoid', {'NCR1': 1, 'FGFBP2': 1, 'SH2D1B': .5}, .15, 1.80),
    ('lymphoid', {'TRAF1': 1}, .25, .60),
    ('myeloid', {'DEFA4': 1, 'DEFA3': 1, 'DEFA1B': 1, 'CD177': 1}, .20, 1.70),
    ('myeloid', {'TREM2': 1, 'FPR2': 1, 'LILRA5': 1}, .20, 1.60),
    ('myeloid', {'P2RY12': 1, 'SMIM35': 1, 'TREM2': .5}, .25, 1.20),
    ('myeloid', {'GYPB': 1, 'SLC4A1': 1}, .25, 1.20),
    ('myeloid', {'CD1E': 1, 'LILRA4': 1, 'PLD4': 1}, .30, .65),
    ('myeloid', {'CPA3': 1, 'TPSAB1': 1, 'TPSB2': 1}, .35, .50),
    ('mesenchymal', {'FABP4': 1}, .25, 1.00),
    ('mesenchymal', {'KCNMB1': 1}, .20, 1.40),
    ('mesenchymal', {'CCL11': 1}, .20, 1.20),
    ('mesenchymal', {'VEGFD': 1}, .20, 1.20),
    ('mesenchymal', {'IBSP': 1, 'MEPE': .5}, .30, 1.00),
    ('neural', {'OPALIN': 1, 'MOG': 1, 'ST18': 1}, .20, 1.40),
    ('neural', {'GRIP1': 1, 'OR14I1': 1, 'MCHR2': .5}, .15, 1.40),
    ('neural', {'S100B': 1, 'RLBP1': .5, 'RGR': .5}, .25, .70),
    ('endocrine', {'SLC30A8': 1}, .20, 2.00),
    ('endocrine', {'INS': 1}, .30, .60),
    ('endocrine', {'INSL5': 1, 'PYY': 1}, .20, 1.60),
    ('endocrine', {'GHRL': 1}, .35, .65),
    ('striated_muscle', {'MYBPC3': 1, 'TECRL': 1, 'TNNT2': 1}, .20, 1.80),
    ('striated_muscle', {'MYL1': 1, 'MYH2': 1, 'MYOG': 1}, .20, 1.80),
]


def build(features, classes):
    idx = {gene: i for i, gene in enumerate(features)}
    cid = {name: i for i, name in enumerate(classes)}
    # Saturate the most broadly represented epithelial subtypes. A second
    # hinge subtracts evidence above the cap; this is still one hidden layer.
    capped = set(range(14))
    n, k, h = len(features), len(classes), len(RULES) + len(capped)
    w0 = np.zeros((k, n), dtype=np.float64)
    b = np.zeros(k, dtype=np.float64)
    b[cid['epithelial']] = .20
    w1 = np.zeros((h, n), dtype=np.float64)
    b1 = np.zeros(h, dtype=np.float64)
    w2 = np.zeros((k, h), dtype=np.float64)
    cap_j = len(RULES)
    for j, (lineage, genes, threshold, strength) in enumerate(RULES):
        if lineage == 'epithelial':
            coherent = {'SFTPC', 'AQP8', 'AMY2A', 'CYP8B1', 'SLC22A6',
                        'MUC2', 'MEP1B', 'LCE2B'}
            if coherent.intersection(genes):
                strength *= 1.10
            else:
                threshold += .10
                strength *= .70
        total = sum(genes.values())
        b1[j] = -threshold
        for gene, importance in genes.items():
            median, low = PROMOTERS[gene]
            scale = max(.25, median - low)
            coefficient = importance / (total * scale)
            w1[j, idx[gene]] = -coefficient
            b1[j] += coefficient * median
        w2[cid[lineage], j] = strength
        if j in capped:
            w1[cap_j] = w1[j]
            b1[cap_j] = b1[j] - .65
            w2[cid[lineage], cap_j] = -strength
            cap_j += 1
    return {'W0': w0, 'b': b, 'W1': w1, 'b1': b1, 'W2': w2}
