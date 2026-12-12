"""Hand-specified promoter methylation lineage classifier; never fitted."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    cls = {name: i for i, name in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)), dtype=float)
    b = np.zeros(len(classes), dtype=float)
    b[cls['epithelial']] = 0.85
    b[cls['mesenchymal']] = 0.36
    hidden, offsets, outputs = [], [], []

    def evidence(label, genes, threshold, strength):
        # Each unit reports hypomethylation of a promoter or a small coherent
        # marker group. Averaging within groups prevents redundant markers
        # from giving a cell subtype an arbitrary numerical advantage.
        row = np.zeros(len(features), dtype=float)
        if isinstance(genes, str):
            genes = {genes: 1.0}
        total = sum(genes.values())
        for gene, weight in genes.items():
            row[idx[gene]] = -weight / total
        out = np.zeros(len(classes), dtype=float)
        out[cls[label]] = strength
        hidden.append(row)
        offsets.append(threshold)
        outputs.append(out)

    # Blood lineages: separate B, T and NK evidence; separate granulocyte,
    # monocyte/macrophage and erythroid evidence.
    evidence('lymphoid', {'MS4A1': 1, 'FCRL1': 1}, 0.48, 4.0)
    evidence('lymphoid', 'VPREB3', 0.69, 2.0)
    evidence('lymphoid', {'TRBV6-5': 1, 'TRBV6-6': 2, 'TRAV13-1': 1}, 0.66, 5.0)
    evidence('lymphoid', {'NCR1': 1, 'FGFBP2': 1}, 0.40, 3.5)
    evidence('lymphoid', 'SH2D1B', 0.77, 2.5)
    evidence('lymphoid', 'TRAF1', 0.52, 1.8)
    evidence('myeloid', {'DEFA4': 1, 'DEFA3': 1, 'DEFA1B': 1}, 0.66, 4.5)
    evidence('myeloid', 'CD177', 0.40, 3.0)
    evidence('myeloid', 'TREM2', 0.62, 3.5)
    evidence('myeloid', {'FPR2': 1, 'LILRA5': 1}, 0.55, 6.0)
    evidence('myeloid', 'CD1E', 0.24, 2.0)
    evidence('myeloid', {'GYPB': 1, 'SLC4A1': 1}, 0.77, 5.0)
    evidence('myeloid', {'LILRA4': 1, 'PLD4': 1}, 0.60, 2.0)
    evidence('myeloid', {'CPA3': 1, 'TPSAB1': 1, 'TPSB2': 1}, 0.59, 2.0)

    # Vascular endothelium: adhesion, vessel/platelet matrix and capillary
    # markers. RBP7 has modest dynamic range and only a small contribution.
    evidence('endothelial', 'CD300LG', 0.33, 5.0)
    evidence('endothelial', 'SELE', 0.64, 4.0)
    evidence('endothelial', 'MMRN1', 0.40, 3.0)
    evidence('endothelial', 'RBP7', 0.10, 3.0)
    evidence('endothelial', 'CCL21', 0.71, 2.5)

    # Mesenchymal cells include distinct adipose, fibroblast, smooth-muscle
    # and bone programs. CpG-island developmental genes receive no weight.
    evidence('mesenchymal', 'FABP4', 0.51, 3.3)
    evidence('mesenchymal', 'KCNMB1', 0.30, 4.5)
    evidence('mesenchymal', {'CCL11': 1, 'VEGFD': 1}, 0.53, 4.0)
    evidence('mesenchymal', 'PAMR1', 0.085, 4.0)
    evidence('mesenchymal', 'LRRC15', 0.20, 3.0)
    evidence('mesenchymal', {'IBSP': 1, 'MEPE': 1}, 0.61, 3.5)

    # Neural evidence is concentrated in the variable, non-island markers.
    evidence('neural', {'OPALIN': 1, 'MOG': 1}, 0.67, 4.0)
    evidence('neural', 'ST18', 0.65, 3.0)
    evidence('neural', 'GRIP1', 0.46, 3.0)
    evidence('neural', 'S100B', 0.40, 2.5)
    evidence('neural', {'RLBP1': 1, 'RGR': 1}, 0.53, 2.0)
    evidence('neural', 'GUCA1C', 0.52, 1.5)

    # Islet zinc transport and hormone genes, plus gut endocrine markers.
    evidence('endocrine', 'SLC30A8', 0.62, 4.5)
    evidence('endocrine', 'INS', 0.62, 3.0)
    evidence('endocrine', 'PPY', 0.79, 2.0)
    evidence('endocrine', 'INSL5', 0.66, 3.5)
    evidence('endocrine', 'PYY', 0.34, 3.0)
    evidence('endocrine', 'GHRL', 0.52, 2.0)

    evidence('striated_muscle', {'MYBPC3': 1, 'TECRL': 1}, 0.59, 4.0)
    evidence('striated_muscle', 'TNNT2', 0.40, 3.0)
    evidence('striated_muscle', {'MYL1': 1, 'MYOG': 1}, 0.75, 4.0)
    evidence('striated_muscle', 'MYH2', 0.42, 3.5)

    # Epithelial tissue programs are alternatives, not universal epithelial
    # genes. Each contributes only when its methylation falls below a gate.
    evidence('epithelial', {'SFTPC': 1, 'SFTPA1': 1, 'SFTPA2': 1}, 0.55, 2.4)
    evidence('epithelial', {'AGER': 1, 'MS4A15': 1}, 0.60, 2.0)
    evidence('epithelial', {'AMY2A': 1, 'CELA2B': 1, 'CELA3A': 1}, 0.66, 2.8)
    evidence('epithelial', {'CYP8B1': 1, 'CCL16': 1, 'MBL2': 1}, 0.67, 2.8)
    evidence('epithelial', 'AQP8', 0.55, 2.3)
    evidence('epithelial', {'MUC2': 1, 'CLCA1': 1, 'MS4A12': 1}, 0.64, 2.3)
    evidence('epithelial', {'MEP1B': 1, 'RBP2': 1, 'FABP6': 1}, 0.66, 2.3)
    evidence('epithelial', {'GKN1': 1, 'ATP4B': 1}, 0.58, 2.0)
    evidence('epithelial', {'SLC22A6': 1, 'SLC22A12': 1, 'CLTRN': 1}, 0.49, 2.3)
    evidence('epithelial', {'UPK1A': 1, 'UPK3B': 1}, 0.45, 2.0)
    evidence('epithelial', {'LCE2B': 1, 'IGFL1': 1, 'KPRP': 1, 'LIPN': 1}, 0.51, 2.5)
    evidence('epithelial', {'KLK3': 1, 'KLK2': 1, 'ACP3': 1}, 0.47, 2.0)
    evidence('epithelial', {'CDHR4': 1, 'CROCC2': 1, 'DNAH5': 1}, 0.51, 2.0)
    evidence('epithelial', 'CLDN19', 0.53, 1.8)
    evidence('epithelial', {'DEFA5': 1, 'DEFA6': 1, 'ITLN2': 1}, 0.64, 1.8)
    evidence('epithelial', {'SCGB1D1': 1, 'SMR3B': 1, 'MUC7': 1}, 0.54, 1.6)
    evidence('epithelial', {'LCN6': 1, 'LCN15': 1, 'OVGP1': 1}, 0.55, 1.5)
    evidence('epithelial', 'FXYD4', 0.68, 1.8)
    evidence('epithelial', 'TMEM207', 0.70, 1.8)
    evidence('epithelial', 'MMP26', 0.28, 1.8)
    evidence('epithelial', 'KRTAP1-1', 0.50, 1.5)
    evidence('epithelial', 'ANGPTL6', 0.54, 1.5)
    evidence('epithelial', {'LALBA': 1, 'BTN1A1': 1}, 0.78, 2.0)

    return {'W0': W0, 'b': b, 'W1': np.asarray(hidden),
            'b1': np.asarray(offsets), 'W2': np.asarray(outputs).T}
