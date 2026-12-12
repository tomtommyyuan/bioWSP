import numpy as np


def build(features, classes):
    """Compile fixed immunological marker rules into a one-hidden-layer model.

    All constants below are hand specified. A signal is min(sum(a_g*x_g)/s, 1)
    for nonnegative log-normalized expression. Independent signals allow marker
    dropout; saturation limits the influence of ambient or abundant transcripts.
    This function only uses its arguments and numpy, and performs no fitting.
    """
    gene_index = {g: i for i, g in enumerate(features)}
    class_index = {c: i for i, c in enumerate(classes)}

    B = ("B_naive", "B_memory")
    MONO = ("CD14_monocyte", "CD16_monocyte")
    NK = ("NK_CD56dim", "NK_CD56bright")
    DC = ("cDC2", "pDC")
    CD4 = ("CD4_naive_T", "CD4_TCM", "CD4_TEM")
    CD8 = ("CD8_naive_T", "CD8_TEM")
    NAIVE_T = ("CD4_naive_T", "CD8_naive_T")
    T = CD4 + ("Treg",) + CD8 + ("MAIT", "gamma_delta_T")

    # Modest fixed offsets express the evidence required for each subtype;
    # they are not fitted frequencies or estimates from the evaluation set.
    offsets = {
        "B_naive": -0.10,
        "B_memory": 0.30,
        "CD14_monocyte": 0.00,
        "CD16_monocyte": -0.50,
        "NK_CD56dim": 0.00,
        "NK_CD56bright": -0.60,
        "cDC2": -0.70,
        "pDC": -1.00,
        "CD4_naive_T": 0.00,
        "CD4_TCM": -0.20,
        "CD4_TEM": -0.40,
        "Treg": -1.40,
        "CD8_naive_T": -0.60,
        "CD8_TEM": -1.00,
        "MAIT": -2.20,
        "gamma_delta_T": -1.80,
    }
    if len(classes) != 16 or set(classes) != set(offsets):
        raise ValueError("Expected the 16 cell-population names in TASK.md")

    def out(*group_terms, **individual_terms):
        """Add shared lineage weights and individual subtype adjustments."""
        result = np.zeros(len(classes), dtype=np.float64)
        for group, value in group_terms:
            for name in group:
                result[class_index[name]] += value
        for name, value in individual_terms.items():
            result[class_index[name]] += value
        return result

    signals = []

    def add(name, genes, scale, effects):
        # A string is shorthand for equally weighted markers. Scales are fixed
        # expression thresholds, not statistics of the supplied features.
        if isinstance(genes, str):
            genes = {g: 1.0 for g in genes.split()}
        signals.append((name, genes, float(scale), effects))

    # Broad lineage evidence. TCR and CD3 signals are separate so that the
    # gamma-delta lineage need not express alpha-beta constant chains strongly.
    add("alpha_beta_TCR", {"TRAC": 1, "TRBC1": .8, "TRBC2": .8}, 6,
        out((T, 2.5), (NK, -2), (MONO, -.8), (B, -.8), (DC, -.8)))
    add("CD3_complex", "CD3D CD3E CD3G", 5,
        out((T, 3), (NK, -2.5), (MONO, -1.2), (B, -1.2), (DC, -1.2)))
    add("T_accessory", {"CD5": 1, "CD6": 1, "TRAT1": 1, "LCK": .5}, 4,
        out((T, .9), (NK, -.3), (MONO, -.3), (B, -.3), (DC, -.3)))
    add("B_receptor", {"MS4A1": 1, "CD79A": 1, "CD79B": .6}, 6,
        out((B, 4), (T, -2.5), (NK, -2), (MONO, -1), (DC, -.6)))
    add("B_identity", {"CD19": 1, "CD22": 1, "CD72": 1, "BLK": .7,
                       "PAX5": .7}, 4,
        out((B, 1.5), (T, -.8), (NK, -.8), (MONO, -.8), (DC, -.5)))
    add("myeloid_lysosomal", {"LYZ": 1, "CTSS": .6, "CST3": .4,
                              "AIF1": .5}, 10,
        out((MONO, 2), (T, -1.2), (NK, -.9), (B, -.7), cDC2=1.3, pDC=.5))
    add("monocyte_identity", "LST1 LILRB1 LILRB2 FCGR2A", 7,
        out((MONO, 2.3), (T, -1), (B, -.5), (NK, -.6), cDC2=.1, pDC=-.6))
    add("innate_adaptors", "TYROBP FCER1G", 7,
        out((NK, 2.4), (MONO, .9), (T, -1.5), (B, -.7),
            cDC2=.2, pDC=-.5, gamma_delta_T=.5))
    add("cytotoxic_program", {"NKG7": 1, "PRF1": .8, "CTSW": .4,
                               "CST7": .4}, 8,
        out((NK, 1.5), (NAIVE_T, -1), (B, -.6), (MONO, -.2),
            CD4_TCM=-.6, CD4_TEM=.2, Treg=-.5, CD8_TEM=1,
            MAIT=.7, gamma_delta_T=.8, cDC2=-.4, pDC=-.5))
    add("granulysin", "GNLY", 4,
        out((NK, 1.4), (CD4, -.5), (B, -.3), (MONO, -.2), (DC, -.5),
            Treg=-.6, CD8_naive_T=-.7, MAIT=.15, gamma_delta_T=.25))
    add("NK_receptor", "KLRD1", 2.8,
        out((NK, 1), CD4_naive_T=-.3, CD4_TCM=-.3, CD4_TEM=-.15,
            Treg=-.3, CD8_naive_T=-.3, CD8_TEM=.3, MAIT=.15, gamma_delta_T=.5))
    add("antigen_presentation", {"CD74": .7, "HLA-DRA": .6,
                                 "HLA-DPA1": .3, "HLA-DPB1": .3}, 9,
        out((B, 1), (MONO, .2), cDC2=1.2, pDC=.8))

    # Naive B cells retain TCL1A/IgD. Memory includes unswitched intermediate
    # B cells: CD27 and the memory program can outweigh retained IGHM/IGHD.
    add("B_immaturity", "TCL1A", 2.7, out(B_naive=2.6, B_memory=-1))
    add("IgD", "IGHD", 3, out(B_naive=1.1, B_memory=-.25))
    add("naive_B_receptors", "FCER2 IL4R", 3.5, out(B_naive=1, B_memory=-.25))
    add("switched_immunoglobulin", "IGHG1 IGHG2 IGHG3 IGHG4 IGHA1 IGHA2", 4.5,
        out(B_naive=-1.4, B_memory=2))
    add("B_memory_CD27", "CD27", 2.2, out(B_naive=-.4, B_memory=1.1))
    add("B_memory_program", {"TNFRSF13B": 1, "AIM2": .8, "FCRL2": .7,
                             "FCRL3": .4, "FCRL5": .7, "COCH": .5}, 4.5,
        out(B_naive=-.5, B_memory=1.5))
    add("IgM", "IGHM", 4, out(B_naive=.3, B_memory=.2))

    # Classical versus non-classical monocytes. FCGR3A alone is insufficient:
    # it is also an NK marker, so monocyte identity and CDKN1C/TCF7L2 matter.
    add("inflammatory_monocyte", {"S100A8": .8, "S100A9": .8, "S100A12": 1}, 13,
        out(CD14_monocyte=2.5, CD16_monocyte=-1, cDC2=-1.2, pDC=-.5))
    add("classical_monocyte", {"CD14": .8, "FCN1": 1, "VCAN": 1}, 8,
        out((NK, -.3), CD14_monocyte=2, CD16_monocyte=-.7, cDC2=-.6))
    add("CD16", "FCGR3A", 4,
        out(CD16_monocyte=1.6, CD14_monocyte=-.4, NK_CD56dim=.9,
            NK_CD56bright=-.9, cDC2=-.4, pDC=-.3))
    add("nonclassical_identity", {"CDKN1C": 1, "TCF7L2": 1, "LILRA1": .7}, 3,
        out(CD16_monocyte=2, CD14_monocyte=-.3))
    add("nonclassical_support", {"MS4A7": .8, "IFITM3": .35,
                                 "SIGLEC10": .6, "RHOC": .2}, 6,
        out(CD16_monocyte=1, CD14_monocyte=.1))

    # Dendritic populations have several independent specific markers. GZMB
    # helps pDCs only against the full cytotoxic and lineage context above.
    add("DC_FCER1A", "FCER1A", 2.7,
        out((MONO, -.5), (B, -.25), (NK, -.4), cDC2=3.2, pDC=-.4))
    add("DC_type_2", {"CD1C": 1, "CLEC10A": 1, "CD1E": .8}, 5,
        out((MONO, -.7), (B, -.2), cDC2=3.7, pDC=-.4))
    add("pDC_surface", {"LILRA4": 1, "CLEC4C": 1, "IL3RA": .8}, 4.5,
        out((B, -.4), (MONO, -.5), (NK, -.5), (T, -.5), pDC=4, cDC2=-.5))
    add("pDC_program", {"TCF4": .8, "PLD4": .7, "PACSIN1": 1,
                         "SERPINF1": .8, "PTCRA": .8}, 6,
        out(pDC=2.8))
    add("J_chain", "JCHAIN", 3, out(pDC=1.4))
    add("granzyme_B", "GZMB", 4,
        out(pDC=1.2, NK_CD56dim=.5, NK_CD56bright=-.25, CD8_TEM=.25,
            gamma_delta_T=.2, CD4_naive_T=-.4, CD4_TCM=-.3, CD4_TEM=-.1,
            Treg=-.2, CD8_naive_T=-.5))

    # CD8B is more informative for conventional CD8 T cells than CD8A,
    # which can also occur in NK cells and unconventional T populations.
    add("CD8_alpha", "CD8A", 3,
        out((CD8, 2), (CD4, -1), Treg=-1, MAIT=.5))
    add("CD8_beta", {"CD8B": 1, "LINC02446": .35}, 2.2,
        out((CD8, 3), (CD4, -2), Treg=-2, gamma_delta_T=-.5))
    add("CD4", "CD4", 2,
        out((CD4, .9), (CD8, -.8), Treg=.5, MAIT=-.4, gamma_delta_T=-.4))

    # A resting/naive gradient and a separate memory gradient. TCM retains
    # homing markers but has more IL7R/S100A4/AQP3 than a typical naive cell.
    add("LEF1", "LEF1", 2.5,
        out((NAIVE_T, 1.6), CD4_TCM=.2, CD4_TEM=-.9, Treg=-.2,
            CD8_TEM=-1.3, MAIT=-.5, gamma_delta_T=-.5))
    add("TCF7", "TCF7", 2.5,
        out((NAIVE_T, 1.2), CD4_TCM=.4, CD4_TEM=-.8,
            CD8_TEM=-.9, MAIT=-.5, gamma_delta_T=-.4, NK_CD56bright=.25))
    add("CCR7", "CCR7", 2.5,
        out((NAIVE_T, .9), CD4_TCM=.8, CD4_TEM=-.9, Treg=.2,
            CD8_TEM=-.9, MAIT=-.4, gamma_delta_T=-.4))
    add("SELL", "SELL", 2.5,
        out((NAIVE_T, .7), CD4_TCM=.5, CD4_TEM=-.5, Treg=.1,
            CD8_TEM=-.5, MAIT=-.3, gamma_delta_T=-.2, NK_CD56bright=.2))
    add("naive_T_support", {"MAL": 1, "NOSIP": .4, "NELL2": .4}, 5,
        out((NAIVE_T, .8), CD4_TCM=.15, CD4_TEM=-.2, CD8_TEM=-.4))
    add("IL7R", "IL7R", 3.5,
        out(CD4_naive_T=.4, CD4_TCM=1, CD4_TEM=.8, Treg=.1,
            CD8_naive_T=.1, MAIT=.5, gamma_delta_T=-.3, NK_CD56bright=.25))
    add("memory_S100A4", "S100A4", 3,
        out((NAIVE_T, -1), CD4_TCM=.9, CD4_TEM=.7, Treg=.3,
            CD8_TEM=.5, MAIT=.3, gamma_delta_T=.1))
    add("memory_AQP3", "AQP3", 2,
        out(CD4_naive_T=-.4, CD4_TCM=.9, CD4_TEM=.5, Treg=.15,
            CD8_naive_T=-.3, CD8_TEM=.2))
    add("effector_ANXA1", "ANXA1", 3,
        out((NAIVE_T, -.6), CD4_TCM=.2, CD4_TEM=.9, Treg=.1,
            CD8_TEM=.5, MAIT=.3, gamma_delta_T=.2))
    add("T_activation_IL32", "IL32", 4,
        out((NAIVE_T, -.15), CD4_TCM=.1, CD4_TEM=.45, Treg=.15, CD8_TEM=.2))
    add("granzyme_K", "GZMK", 3,
        out((NAIVE_T, -.5), CD4_TEM=1, CD8_TEM=1, MAIT=.7,
            gamma_delta_T=.2, NK_CD56bright=1.4, NK_CD56dim=-.15))
    add("CCL5", "CCL5", 4,
        out((NAIVE_T, -1.3), CD4_TCM=-.8, CD4_TEM=.7, CD8_TEM=1.4,
            MAIT=.5, gamma_delta_T=.6, NK_CD56dim=.5, NK_CD56bright=-.25))
    add("effector_granzymes", {"GZMA": 1, "GZMH": 1, "CTSW": .5}, 7,
        out((NAIVE_T, -.8), CD4_TCM=-.3, CD4_TEM=.6, CD8_TEM=1.2,
            MAIT=.7, gamma_delta_T=.6, NK_CD56dim=.5, NK_CD56bright=.25))

    # Regulatory identity is distributed across lineage-defining FOXP3,
    # receptors, and an independent supporting program. TIGIT is weak evidence
    # because activated/cytotoxic conventional T cells can express it too.
    add("FOXP3", "FOXP3", 1.8,
        out((CD4, -.6), (CD8, -.4), Treg=3))
    add("IL2RA", "IL2RA", 2,
        out((CD4, -.4), (CD8, -.2), Treg=2.5))
    add("CTLA4", "CTLA4", 2.5,
        out((CD4, -.25), (CD8, -.15), Treg=2.5))
    add("regulatory_support", {"IKZF2": 1, "RTKN2": 1, "LRRC32": .7,
                                "TNFRSF18": .6}, 3.5,
        out((CD4, -.2), Treg=2))
    add("TIGIT", "TIGIT", 2.5, out(Treg=.8))

    # MAIT evidence requires more than KLRB1: SLC4A10 and the PLZF/IL18
    # program separate it from KLRB1-positive conventional memory cells.
    add("KLRB1", "KLRB1", 3,
        out(MAIT=1.6, CD4_TEM=.45, CD4_TCM=.15, Treg=.1, NK_CD56bright=.1))
    add("MAIT_SLC4A10", "SLC4A10", 2.3,
        out((NK, -.5), MAIT=3.2, CD8_TEM=-.8, CD4_TEM=-.5, gamma_delta_T=-.7))
    add("MAIT_program", {"ZBTB16": 1, "RORC": .8, "CCR6": .65, "DPP4": .5}, 4,
        out(MAIT=1.8, gamma_delta_T=.2))
    add("MAIT_IL18", {"IL18R1": .7, "IL18RAP": 1, "NCR3": .6}, 4,
        out((NK, .1), MAIT=1.5, gamma_delta_T=.2))
    add("MAIT_TCR", "TRAV1-2", 2, out(MAIT=1.2, gamma_delta_T=-.25))

    # TRDC can occur in NK RNA, so the gamma chains and CD3 context carry
    # independent weight. No NK penalty is attached to TRDC alone.
    add("delta_constant", "TRDC", 3.5,
        out((CD4, -.4), (CD8, -.5), Treg=-.4, MAIT=-.4, gamma_delta_T=2.4))
    add("gamma_constant", "TRGC1 TRGC2", 3,
        out((CD4, -.8), (CD8, -1), (NK, -.9),
            Treg=-.8, MAIT=-.7, gamma_delta_T=4.2))
    add("gamma_delta_variable", "TRDV1 TRDV2 TRGV9", 2.3,
        out((CD8, -.4), MAIT=-.3, gamma_delta_T=1.6))

    # CD56-bright cells favor XCL/GZMK/KLRC1 and have less of the mature
    # FCGR3A/FGFBP2 program. NCAM1 RNA is supporting evidence, not a requirement.
    add("NK_XCL", "XCL1 XCL2", 3, out(NK_CD56bright=2, NK_CD56dim=-.25))
    add("CD56", "NCAM1", 1.8, out(NK_CD56bright=1.2, NK_CD56dim=.1))
    add("NK_FGFBP2", "FGFBP2", 4,
        out(NK_CD56dim=1.7, NK_CD56bright=-1.3, CD8_TEM=.25, gamma_delta_T=.1))
    add("NK_maturation", {"CX3CR1": 1, "SPON2": 1, "S1PR5": .8,
                           "KLRF1": .7}, 5,
        out(NK_CD56dim=1.2, NK_CD56bright=-.8, CD8_TEM=.15, gamma_delta_T=.1))
    add("NKG2A", "KLRC1", 3, out(NK_CD56bright=.65, NK_CD56dim=.1))

    # Compile m(x) = min(s(x), 1) = 1 - relu(1 - s(x)), since x >= 0.
    # Thus an output weight v adds v to b and -v to W2. The negative input
    # weights implement 1-s(x). This needs only one hidden unit per signal.
    if len(signals) != 64:
        raise AssertionError("The hand-written model must contain 64 signals")
    W0 = np.zeros((len(classes), len(features)), dtype=np.float32)
    W1 = np.zeros((len(signals), len(features)), dtype=np.float32)
    W2 = np.zeros((len(classes), len(signals)), dtype=np.float32)
    b = np.array([offsets[c] for c in classes], dtype=np.float64)
    for h, (_name, genes, scale, effects) in enumerate(signals):
        for gene, coefficient in genes.items():
            if gene in gene_index:
                W1[h, gene_index[gene]] = -coefficient / scale
        W2[:, h] = -effects
        b += effects
    return {
        "W0": W0,
        "b": b.astype(np.float32),
        "W1": W1,
        "b1": np.ones(len(signals), dtype=np.float32),
        "W2": W2,
    }
