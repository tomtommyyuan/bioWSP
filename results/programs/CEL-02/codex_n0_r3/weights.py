"""Hand-specified PBMC marker classifier; no training or external state.

Each marker module is min(sum(a_g * x_g) / cap, 1). Since the
specified RNA inputs are nonnegative, this is exactly a linear term
minus one ReLU. All coefficients and caps below are biological design
choices, not estimates from observations or synthetic examples.
"""

import numpy as np


def build(features, classes):
    expected = {
        "B_cell", "CD14_monocyte", "NK_cell", "CD4_memory_T",
        "CD8_naive_T", "CD4_naive_T", "Treg",
    }
    if len(classes) != 7 or set(classes) != expected:
        raise ValueError("Expected the seven cell types specified in TASK.md")
    gene_index = {name: i for i, name in enumerate(features)}
    class_index = {name: i for i, name in enumerate(classes)}
    n_genes = len(features)
    modules = []

    B = "B_cell"
    M = "CD14_monocyte"
    K = "NK_cell"
    TM = "CD4_memory_T"
    T8 = "CD8_naive_T"
    TN = "CD4_naive_T"
    R = "Treg"
    t_cells = (TM, T8, TN, R)
    cd4_cells = (TM, TN, R)

    def add(name, genes, cap, effects):
        """Record one bounded, nonnegative marker-expression module."""
        if isinstance(genes, str):
            genes = {genes: 1.0}
        if cap <= 0 or any(value < 0 for value in genes.values()):
            raise ValueError("Marker modules require positive caps and weights")
        modules.append((name, genes, float(cap), effects))

    def lineage(non_t, t_effect):
        return dict(non_t, **{name: t_effect for name in t_cells})

    # Independent B-cell identity, antigen-presentation and immunoglobulin
    # evidence. HLA class II alone is deliberately weak because monocytes
    # also express it; TCL1A is not required for a memory B cell.
    add("B receptor", {"CD79A": .9, "CD79B": .7, "MS4A1": 1.0}, 4.0,
        lineage({B: 7.0, M: -1.0, K: -1.0}, -2.4))
    add("B identity", {"CD19": 1.0, "CD22": .7, "BANK1": .6,
                       "BLK": .5, "FCRL1": .7, "PAX5": .5}, 2.8,
        lineage({B: 2.4, M: -.2, K: -.4}, -.6))
    add("B immunoglobulin", {"IGHM": .7, "IGHD": .6, "TCL1A": .4,
                             "VPREB3": .6}, 4.0, {B: 1.4})
    add("antigen presentation", {"CD74": .7, "HLA-DRA": .3}, 5.0,
        {B: .8, M: .4})

    # CD14 and FCN1 provide classical-monocyte specificity. LYZ and the
    # S100 genes give dropout-tolerant support, with bounded contributions.
    add("lysozyme", "LYZ", 5.0,
        lineage({M: 4.0, B: -.6, K: -.8}, -1.6))
    add("classical monocyte", {"CD14": 1.0, "FCN1": 1.0}, 3.0,
        lineage({M: 4.2, B: -.8, K: -1.0}, -1.8))
    add("inflammatory myeloid", {"S100A8": .6, "S100A9": .6,
                                 "S100A12": .5, "VCAN": .6}, 5.0,
        lineage({M: 2.0, B: -.4, K: -.4}, -.7))
    add("monocyte support", {"LST1": .5, "CTSS": .3, "AIF1": .5,
                             "MS4A7": .6, "LGALS3": .3}, 4.0,
        lineage({M: 2.4, B: -.2, K: -.4}, -.8))
    add("myeloid identity", {"CSF1R": .5, "LILRB2": .7, "MNDA": .7,
                             "CLEC7A": .5, "SPI1": .3}, 3.0,
        lineage({M: 1.5, B: -.4, K: -.4}, -.6))

    # CD56/NCAM1 RNA is sparse. Cytolytic genes plus NK receptors and
    # innate adaptors supply complementary evidence. CD3/TRAC below
    # counterbalance cytotoxic transcripts in genuine T cells.
    add("NK cytolysis", {"GNLY": .8, "NKG7": .8}, 6.0,
        lineage({K: 6.0, B: -.8, M: -.5}, -1.5))
    add("NK receptors", {"KLRD1": .9, "KLRF1": .8, "NCAM1": .8}, 3.0,
        lineage({K: 3.3, B: -.4, M: -.4}, -.8))
    add("NK effectors", {"PRF1": .7, "GZMB": .6, "GZMH": .6,
                         "CTSW": .4}, 4.0,
        lineage({K: 1.8, M: -.3}, -.35))
    add("innate adaptors", {"TYROBP": .5, "FCER1G": .5,
                            "FCGR3A": .3, "SH2D1B": .8}, 5.0,
        lineage({K: 1.7, M: .7, B: -.3}, -.7))
    add("NK trafficking", {"XCL1": .7, "XCL2": .7, "S1PR5": .8}, 2.8,
        {K: 1.2})

    # The same T-lineage score goes to every T subtype. TRBC/CD2/LCK
    # support a sparse CD3 measurement but do not independently define NK.
    add("T receptor", {"CD3D": 1.0, "CD3E": 1.0, "CD3G": .6,
                        "TRAC": .8}, 4.5,
        lineage({B: -2.0, M: -2.0, K: -2.0}, 5.8))
    add("T identity support", {"TRBC1": .7, "TRBC2": .7, "CD2": .5,
                                "LCK": .4, "BCL11B": .5}, 4.0,
        lineage({B: -.5, M: -.5, K: -.2}, 2.2))

    # CD8B is more lineage-specific than CD8A. CD4 RNA is weak evidence
    # and its absence never acts as a hard exclusion of a CD4 cell.
    add("CD4", "CD4", 1.6,
        {**{name: .9 for name in cd4_cells}, T8: -1.2})
    add("CD8 alpha", "CD8A", 2.2,
        {**{name: -1.5 for name in cd4_cells}, T8: 3.8})
    add("CD8 beta", "CD8B", 1.6,
        {**{name: -2.4 for name in cd4_cells}, T8: 4.4})
    add("helper support", "CD40LG", 2.0,
        {**{name: .4 for name in cd4_cells}, T8: -.2})
    add("NELL2", "NELL2", 2.4, {T8: .65, TN: .15})

    # Naive identity is a multi-gene program, not simply IL7R or CCR7
    # positivity. Tregs can retain either a naive or a memory program.
    add("naive transcription", {"CCR7": 1.0, "LEF1": 1.0, "TCF7": 1.0},
        4.5, {TN: 3.1, T8: 3.1, TM: -1.0, R: 2.3})
    add("MAL", "MAL", 2.2, {TN: 1.2, T8: 1.2, TM: -.4, R: .8})
    add("naive homing", {"SELL": .8, "S1PR1": .7, "KLF2": .3}, 3.5,
        {TN: .7, T8: .7, TM: -.2, R: .4})
    add("quiescent T support", {"NOSIP": .6, "PIK3IP1": .7, "TSHZ2": .8},
        3.0, {TN: .5, T8: .5, R: .3})

    # Abundant S100/IL32 genes are broad state markers, so their effects
    # are modest and saturating. GZMK, KLRB1 and RORA/GPR183 support
    # several different memory compartments without requiring all of them.
    add("S100A4", "S100A4", 3.5, {TM: 1.5, TN: -.5, T8: -.5, R: .9})
    add("S100A6", "S100A6", 4.5, {TM: .55, TN: -.2, T8: -.2, R: .35})
    add("IL32", "IL32", 3.5, {TM: .75, TN: -.2, T8: -.2, R: .65})
    add("ANXA1", "ANXA1", 3.0, {TM: 1.0, TN: -.3, T8: -.3, R: .45})
    add("memory S100 support", {"S100A11": .6, "S100A10": .4}, 3.5,
        {TM: .45, TN: -.15, T8: -.15, R: .3})
    add("GZMK", "GZMK", 2.0, {TM: 1.3, TN: -.6, T8: -.3, R: -.2})
    add("CCL5", "CCL5", 3.0, {TM: .45, TN: -.25, T8: .7})
    add("KLRB1", "KLRB1", 2.0, {TM: 1.15, TN: -.5, T8: -.3, R: .15})
    add("memory differentiation", {"RORA": .8, "GPR183": .6}, 3.0,
        {TM: .85, TN: -.25, T8: -.15, R: .15})
    add("memory adhesion", {"CD44": .6, "ITGB1": .7, "FAS": .6}, 3.5,
        {TM: .6, TN: -.1, T8: -.1, R: .2})
    add("IL7R", "IL7R", 3.0, {TM: .65, TN: .35, T8: -.1, R: -1.35})

    # Regulatory identity: strongest weights on FOXP3, IL2RA and CTLA4;
    # several independent supporting genes accommodate RNA dropout.
    # Activation-associated markers are deliberately weaker. The negative
    # intercept requires positive regulatory evidence, even if IL7R is 0.
    add("FOXP3", "FOXP3", 1.6, {R: 4.3, TM: -.4, TN: -.4, T8: -.2})
    add("IL2RA", "IL2RA", 2.0, {R: 3.0, TM: -.15, TN: -.15})
    add("CTLA4", "CTLA4", 2.0, {R: 2.5, TM: -.1, TN: -.1})
    add("IKZF2", "IKZF2", 2.0, {R: 1.5})
    add("RTKN2", "RTKN2", 2.0, {R: 1.4})
    add("TIGIT", "TIGIT", 2.3, {R: 1.1})
    add("TNFRSF18", "TNFRSF18", 1.8, {R: 1.4})
    add("TNFRSF4", "TNFRSF4", 2.2, {R: .65})
    add("LRRC32", "LRRC32", 1.8, {R: .9})
    add("CCR8", "CCR8", 1.5, {R: 1.1})
    add("FCRL3", "FCRL3", 1.8, {R: .8})
    add("ENTPD1", "ENTPD1", 2.0, {R: .6})
    add("LAYN", "LAYN", 1.8, {R: .6})
    add("ICOS", "ICOS", 2.0, {R: .55})
    add("DUSP4", "DUSP4", 2.0, {R: .55})
    add("CCR4", "CCR4", 2.0, {R: .4})

    # These are conservative defaults and evidence thresholds, not fitted
    # class frequencies. With no informative RNA, CD4 naive is the default.
    intercepts = {B: -.7, M: -.7, K: -.9, TM: -.4,
                  T8: -1.9, TN: .4, R: -2.7}
    b = np.array([intercepts[name] for name in classes], dtype=np.float32)
    if not 1 <= len(modules) <= 64:
        raise ValueError("Hidden layer exceeds the task's size limit")
    W0 = np.zeros((len(classes), n_genes), dtype=np.float32)
    W1 = np.zeros((len(modules), n_genes), dtype=np.float32)
    W2 = np.zeros((len(classes), len(modules)), dtype=np.float32)
    b1 = -np.ones(len(modules), dtype=np.float32)

    for h, (_name, genes, cap, effects) in enumerate(modules):
        # Missing symbols contribute no evidence; duplicate-suffixed
        # annotations are not pooled into the canonical gene arbitrarily.
        for gene, amount in genes.items():
            index = gene_index.get(gene)
            if index is not None:
                W1[h, index] = amount / cap
        for cell_type, effect in effects.items():
            c = class_index[cell_type]
            W0[c] += effect * W1[h]
            W2[c, h] = -effect

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
