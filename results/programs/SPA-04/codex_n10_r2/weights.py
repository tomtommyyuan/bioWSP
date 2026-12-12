"""Hand-specified breast tissue compartment scores; no learned parameters."""

import numpy as np


def build(features, classes):
    idx = {gene: i for i, gene in enumerate(features)}
    rows = {label: i for i, label in enumerate(classes)}
    w = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    caps = {}

    def panel(label, genes, strength, cap=None):
        names = genes.split()
        for gene in names:
            if gene in idx:
                w[rows[label], idx[gene]] += strength / len(names)
                if cap is not None:
                    caps[gene] = cap

    cancer = 'invasive_cancer'
    stroma = 'stroma'
    lymph = 'lymphocytes'
    b[rows[cancer]] = 0.20
    b[rows[lymph]] = 0.05

    # Broad epithelial differentiation shared by luminal and basal cancers.
    panel(cancer, 'EPCAM KRT8 KRT18 KRT19', 1.00, 4.0)
    panel(cancer, 'KRT7 MUC1 CDH1 CLDN3 CLDN4 CLDN7 ELF3 TACSTD2', 0.35, 4.0)
    panel(cancer, 'KRT5 KRT14 KRT17 KRT6A KRT6B KRT16', 0.25)
    panel(cancer, 'AGR2 AGR3 GATA3 FOXA1 ESR1 SPDEF TFF3 SCGB2A2 PIP', 0.15)

    # Structural extracellular matrix plus fibroblast identity.
    panel(stroma, 'COL1A1 COL1A2 COL3A1 DCN LUM', 1.20, 4.0)
    panel(stroma, 'COL6A1 COL6A2 COL6A3 FBLN1 DPT C1S PDGFRA SFRP2', 0.30, 4.0)
    panel(stroma, 'ACTA2 TAGLN MYL9 RGS5 PECAM1 VWF EMCN', 0.10)
    panel(stroma, 'APOD CFD C7 C1R CXCL12 PI16 COL14A1 SPARCL1', 0.20)

    # Both T-cell and B-cell routes contribute: either can dominate a TLS.
    panel(lymph, 'PTPRC CD52 CD37 LTB CORO1A', 0.80, 4.0)
    panel(lymph, 'CD3D CD3E TRBC2 CD2', 0.50, 4.0)
    panel(lymph, 'MS4A1 CD79A CD79B', 1.30, 4.0)
    panel(lymph, 'CD74 HLA-DRA', 0.20, 4.0)
    panel(lymph, 'CXCL13', 0.15, 3.0)
    panel(lymph, 'NKG7 CCL5 GZMA', 0.05)
    # Macrophages express pan-leukocyte genes but are not lymphoid aggregates.
    panel(lymph, 'LST1 TYROBP FCER1G', -0.25)
    panel(lymph, 'C1QA C1QB C1QC', -0.35)

    # Immunoglobulin support is limited by independent leukocyte expression.
    # This includes plasma-rich TLS without allowing ambient Ig alone to win.
    ig = np.zeros(len(features), dtype=np.float64)
    immune = np.zeros(len(features), dtype=np.float64)
    for gene in 'IGKC IGLC2 JCHAIN'.split():
        if gene in idx:
            ig[idx[gene]] = 1.0 / 3.0
    for gene in 'CD52 CD37 PTPRC CD79A'.split():
        if gene in idx:
            immune[idx[gene]] = 1.0 / 4.0
    w[rows[lymph]] += 0.40 * ig

    # x - relu(x - cap) = min(x, cap) for nonnegative expression.
    w1 = np.zeros((len(caps) + 2, len(features)), dtype=np.float64)
    b1 = np.zeros(len(caps) + 2, dtype=np.float64)
    w2 = np.zeros((len(classes), len(caps) + 2), dtype=np.float64)
    for unit, (gene, cap) in enumerate(caps.items()):
        column = idx[gene]
        w1[unit, column] = 1.0
        b1[unit] = -cap
        w2[:, unit] = -w[:, column]
    w1[-2] = ig - immune
    w2[rows[lymph], -2] = -0.40
    # Organized lymphoid tissue can express follicular/reticular chemokines.
    # Limit this evidence by immune identity because stromal cells also make them.
    organizers = np.zeros(len(features), dtype=np.float64)
    for gene in 'CXCL13 CCL19 CCL21'.split():
        if gene in idx:
            organizers[idx[gene]] = 1.0 / 3.0
    w[rows[lymph]] += 0.50 * organizers
    w1[-1] = organizers - immune
    w2[rows[lymph], -1] = -0.50
    return {'W0': w, 'b': b, 'W1': w1, 'b1': b1, 'W2': w2}
