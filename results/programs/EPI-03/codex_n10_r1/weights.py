"""Hand-specified promoter-demethylation modules; no learned parameters."""

import numpy as np


# (training marginal median, training marginal 1st percentile), from TASK.md.
# These unlabeled summaries set units, never gene-to-class associations.
REFERENCE = {
    "FABP4": (.73, .05), "CD300LG": (.38, .12), "RBP7": (.14, .04),
    "AGER": (.81, .48), "ALPP": (.80, .48), "MS4A15": (.67, .31),
    "SFTPC": (.75, .24), "SFTPA1": (.74, .07), "SFTPA2": (.70, .21),
    "PAMR1": (.14, .02), "MS4A1": (.70, .05), "FCRL1": (.50, .07),
    "VPREB3": (.88, .40), "SEMG2": (.87, .57), "CYP4F8": (.57, .16),
    "SEMG1": (.50, .13), "MMP10": (.25, .03),
    "MYBPC3": (.80, .05), "TECRL": (.74, .05), "TNNT2": (.56, .05),
    "UGT2B28": (.81, .16), "CHST4": (.27, .03), "CDHR4": (.75, .41),
    "CROCC2": (.57, .06), "DNAH5": (.66, .27), "UPK1A": (.74, .23),
    "CYP2A13": (.68, .42), "FXYD4": (.84, .41), "AQP2": (.87, .70),
    "AQP8": (.76, .04), "MS4A12": (.82, .52), "CD177": (.49, .12),
    "TMEM207": (.90, .28), "KRTAP1-1": (.67, .26),
    "SELE": (.81, .23), "INSL5": (.84, .36), "LCN15": (.77, .25),
    "PYY": (.44, .21), "GYPB": (.87, .60), "SLC4A1": (.81, .56),
    "AMY2A": (.89, .09), "CELA2B": (.91, .06), "CELA3A": (.86, .03),
    "CLDN19": (.73, .12), "CCL11": (.72, .36), "VEGFD": (.61, .23),
    "GKN1": (.59, .14), "ATP4B": (.84, .55), "GHRL": (.72, .08),
    "PAEP": (.80, .54), "MMP26": (.48, .18), "ANGPTL6": (.74, .06),
    "MBL2": (.85, .43), "CYP8B1": (.85, .11), "CCL16": (.91, .09),
    "IBSP": (.55, .21), "TREM2": (.75, .18), "GRIP1": (.65, .08),
    "MUC2": (.81, .36), "CLCA1": (.80, .42),
    "DEFA4": (.80, .42), "DEFA3": (.83, .45), "DEFA1B": (.80, .28),
    "CD1E": (.34, .07), "TRAF1": (.78, .02), "CCL21": (.88, .52),
    "LRRC15": (.26, .13), "MMRN1": (.59, .03), "UPK3B": (.53, .05),
    "ITLN1": (.60, .38), "P2RY12": (.83, .11), "SMIM35": (.85, .06),
    "MUC7": (.64, .36), "FDCSP": (.73, .34), "RGR": (.62, .06),
    "NCR1": (.40, .11), "FGFBP2": (.53, .25), "SH2D1B": (.86, .65),
    "PCDH15": (.19, .03), "OPALIN": (.78, .29), "MOG": (.81, .34),
    "ST18": (.83, .17), "UCMA": (.68, .32),
    "INS": (.78, .28), "PPY": (.86, .71), "SLC30A8": (.81, .03),
    "KCNMB1": (.44, .04), "IGLV1-50": (.65, .43),
    "IGKV1D-13": (.85, .53), "IGHV2-70": (.60, .38),
    "KLK3": (.66, .42), "ACP3": (.39, .04), "KLK2": (.74, .53),
    "FABP6": (.75, .56), "MEP1B": (.77, .16), "RBP2": (.94, .22),
    "SLC22A6": (.73, .35), "CLTRN": (.47, .04), "SLC22A12": (.71, .37),
    "CLEC9A": (.92, .67), "S100B": (.63, .05), "OVGP1": (.67, .35),
    "OBP2A": (.71, .33), "SCGB1D1": (.62, .34), "CA6": (.93, .68),
    "SMR3B": (.75, .24), "PRB3": (.88, .62),
    "MYL1": (.81, .56), "MYH2": (.58, .20), "MYOG": (.86, .60),
    "LCE2B": (.69, .40), "IGFL1": (.62, .34), "KPRP": (.60, .31),
    "TRBV6-5": (.75, .42), "TRBV6-6": (.81, .16), "TRAV13-1": (.78, .57),
    "DEFA6": (.83, .43), "DEFA5": (.74, .44), "ITLN2": (.80, .59),
    "LILRA4": (.77, .46), "PTCRA": (.82, .27), "PLD4": (.85, .15),
    "CPA3": (.88, .42), "TPSAB1": (.65, .33), "TPSB2": (.74, .51),
    "FPR2": (.63, .37), "LILRA5": (.57, .32), "LIPN": (.82, .18),
}


def build(features, classes):
    idx = {gene: i for i, gene in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    w0 = np.zeros((len(classes), len(features)), dtype=float)
    bias = np.zeros(len(classes), dtype=float)
    bias[ci["epithelial"]] = 1.5
    hidden, offsets, outputs = [], [], []

    def module(lineage, genes, gain=3., threshold=.30, minimum_range=.25):
        """Rectified evidence for a coherent biological subtype.

        A unit averages (median - methylation)/(median - low percentile),
        then subtracts a fixed evidence threshold. Narrow ranges are floored.
        """
        if isinstance(genes, str):
            genes = {gene: 1. for gene in genes.split()}
        row = np.zeros(len(features), dtype=float)
        offset = -threshold
        total = sum(genes.values())
        for gene, importance in genes.items():
            median, low = REFERENCE[gene]
            coefficient = importance / (total * max(median - low, minimum_range))
            row[idx[gene]] = -coefficient
            offset += coefficient * median
        out = np.zeros(len(classes), dtype=float)
        out[ci[lineage]] = gain
        hidden.append(row)
        offsets.append(offset)
        outputs.append(out)

    # Vascular endothelial programs: adhesion, venules and lymphatics.
    module("endothelial", "CD300LG SELE MMRN1", 10., .20)
    module("endothelial", {"CD300LG": 2., "RBP7": 1.}, 4.5, .15, .12)
    module("endothelial", "CCL21 MMRN1 CHST4", 2., .30)
    module("endothelial", "SELE", 1.75, .30)

    # Independent lymphocyte subtypes, plus shared activation machinery.
    module("lymphoid", "MS4A1 FCRL1 VPREB3", 3.6, .25)
    module("lymphoid", {"TRBV6-5": 1., "TRBV6-6": 2., "TRAV13-1": .5}, 5., .20)
    module("lymphoid", {"NCR1": 1., "FGFBP2": 1., "SH2D1B": .3}, 3.8, .25)
    module("lymphoid", "IGLV1-50 IGKV1D-13 IGHV2-70", 1.5, .40)
    module("lymphoid", "TRAF1", 3.2, .35)

    # Myeloid, granulocyte, macrophage, dendritic and erythroid programs.
    module("myeloid", "FPR2 LILRA5", 5., .20)
    module("myeloid", "DEFA4 DEFA3 DEFA1B CD177", 3.2, .30)
    module("myeloid", "TREM2", 3., .30)
    module("myeloid", "P2RY12 SMIM35", 2.5, .35)
    module("myeloid", "LILRA4 PTCRA PLD4", 1.8, .35, .40)
    module("myeloid", "GYPB SLC4A1", 3., .35, .50)
    module("myeloid", "CPA3 TPSAB1 TPSB2", 2., .40, .40)
    module("myeloid", "CD1E CLEC9A", 1.2, .40, .40)

    # Stromal subtypes. FABP4 is also expressed in vascular/myeloid cells,
    # so its isolated evidence is weaker than a complete endothelial module.
    module("mesenchymal", "FABP4", 2.3, .35)
    module("mesenchymal", "KCNMB1", 5.5, .25)
    module("mesenchymal", "CCL11 VEGFD", 6., .20)
    module("mesenchymal", "PAMR1 LRRC15", 2.4, .25, .15)
    module("mesenchymal", "IBSP UCMA", 2., .40)

    # Neurons and oligodendrocytes, avoiding invariant CpG-island promoters.
    module("neural", "GRIP1", 2.4, .25)
    module("neural", "OPALIN MOG ST18", 4., .25)
    module("neural", "S100B", 1.5, .35)
    module("neural", "PCDH15 RGR", .8, .45)

    # SLC30A8 marks the islet program beyond insulin-producing beta cells.
    module("endocrine", "SLC30A8", 4.2, .20)
    module("endocrine", "INS", 2.4, .30)
    module("endocrine", "INSL5 PYY", 3.5, .25)
    module("endocrine", "GHRL", 1.4, .45)

    module("striated_muscle", "MYBPC3 TECRL TNNT2", 4.8, .20)
    module("striated_muscle", "MYL1 MYH2 MYOG", 4.8, .20)

    # Epithelial evidence is an OR of organ/subtype programs.
    module("epithelial", "AGER ALPP MS4A15", 2.5, .40)
    module("epithelial", "SFTPC SFTPA1 SFTPA2", 3., .35)
    module("epithelial", "CDHR4 CROCC2 DNAH5", 2.3, .40)
    module("epithelial", "UPK1A FXYD4", 2.2, .40)
    module("epithelial", "AQP8 MS4A12 TMEM207", 2.5, .35)
    module("epithelial", "AMY2A CELA2B CELA3A", 3.5, .30)
    module("epithelial", "MBL2 CYP8B1 CCL16", 3.5, .30)
    module("epithelial", "MUC2 CLCA1", 2., .40)
    module("epithelial", "DEFA6 DEFA5 ITLN2", 2.2, .40)
    module("epithelial", "GKN1 ATP4B", 2.5, .40)
    module("epithelial", "KLK3 ACP3 KLK2", 2.2, .40)
    module("epithelial", "MEP1B RBP2 FABP6", 2.5, .40)
    module("epithelial", "SLC22A6 CLTRN SLC22A12", 2.5, .35)
    module("epithelial", "LCE2B IGFL1 KPRP LIPN", 2.5, .35)
    module("epithelial", "SCGB1D1 MUC7 SMR3B", 2., .40)
    module("epithelial", "PAEP MMP26 OVGP1", 2., .45)
    module("epithelial", "CLDN19", 1.5, .45)
    module("epithelial", "UPK3B ITLN1", 1.5, .45)
    module("epithelial", "SEMG1 SEMG2 CYP4F8", 2., .45)

    return {"W0": w0, "b": bias, "W1": np.asarray(hidden),
            "b1": np.asarray(offsets), "W2": np.asarray(outputs).T}
