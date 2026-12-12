"""Knowledge-only breast tissue compartment classifier; no learned parameters.

Every panel, coefficient, and threshold below is a hand-written constant.
The input is the specified log1p(10,000 * UMI / library_size) expression.
"""

import numpy as np


def build(features, classes):
    """Return a deterministic, sparse marker-panel network in the required form."""
    idx = {gene: i for i, gene in enumerate(features)}
    class_idx = {name: i for i, name in enumerate(classes)}
    names = ("invasive_cancer", "stroma", "lymphocytes")
    if len(classes) != 3 or set(classes) != set(names):
        raise ValueError("Expected invasive_cancer, stroma, and lymphocytes")

    n = len(features)
    w0 = np.zeros((3, n), dtype=np.float32)
    bias = np.zeros(3, dtype=np.float32)
    bias[class_idx["invasive_cancer"]] = 0.45
    bias[class_idx["lymphocytes"]] = -0.35
    hidden_weights, hidden_biases, output_weights = [], [], []

    def panel(gene_weights):
        # Renormalize only over available names, never over observed expression.
        vector = np.zeros(n, dtype=np.float32)
        denominator = sum(w for g, w in gene_weights.items() if g in idx)
        if denominator:
            for gene, weight in gene_weights.items():
                if gene in idx:
                    vector[idx[gene]] = weight / denominator
        return vector

    def evidence(vector, lower, upper, coefficients):
        # clip(vector @ x - lower, 0, upper - lower), using two ReLUs.
        # The dead zone discounts weak admixture; the ceiling limits dominance
        # by highly abundant transcripts or one strongly expressed program.
        output = np.zeros(3, dtype=np.float32)
        for name, coefficient in zip(names, coefficients):
            output[class_idx[name]] = coefficient
        hidden_weights.extend((vector.copy(), vector.copy()))
        hidden_biases.extend((-lower, -upper))
        output_weights.extend((output, -output))

    # Coefficients throughout are (cancer, stroma, lymphocytes).
    # Epithelial identity opposes both other calls because the invasive label
    # explicitly includes carcinoma mixed with connective tissue or leukocytes.
    keratins = panel({
        "KRT8": 0.26, "KRT18": 0.26, "KRT19": 0.34, "KRT7": 0.14,
    })
    evidence(keratins, 0.35, 4.00, (1.10, -0.70, -0.80))

    epithelial_surface = panel({
        "EPCAM": 0.22, "TACSTD2": 0.14, "CLDN4": 0.15,
        "CLDN3": 0.10, "CLDN7": 0.10, "CDH1": 0.10,
        "MAL2": 0.08, "ELF3": 0.06, "MUC1": 0.05,
    })
    evidence(epithelial_surface, 0.25, 2.90, (1.00, -0.45, -0.65))

    luminal_secretory = panel({
        "AGR2": 0.24, "AGR3": 0.08, "TFF1": 0.15, "TFF3": 0.15,
        "SCGB2A2": 0.14, "SCGB1D2": 0.08, "PIP": 0.10, "SPDEF": 0.06,
    })
    evidence(luminal_secretory, 0.40, 3.00, (0.60, -0.10, -0.10))

    basal_keratins = panel({
        "KRT5": 0.20, "KRT14": 0.18, "KRT17": 0.26,
        "KRT6A": 0.12, "KRT6B": 0.06, "KRT16": 0.08, "KRT15": 0.10,
    })
    evidence(basal_keratins, 0.35, 3.00, (0.70, -0.15, -0.15))

    epithelial_structure = panel({
        "FXYD3": 0.25, "S100A14": 0.20, "SFN": 0.15,
        "DSP": 0.15, "PERP": 0.15, "GRHL2": 0.10,
    })
    evidence(epithelial_structure, 0.60, 2.60, (0.35, -0.08, -0.08))

    # This is supplementary: ESR1/PGR absence must not imply absence of cancer.
    luminal_regulators = panel({
        "ESR1": 0.32, "FOXA1": 0.32, "GATA3": 0.14,
        "PGR": 0.10, "TFAP2C": 0.12,
    })
    evidence(luminal_regulators, 0.50, 2.50, (0.30, 0.00, 0.00))

    fibroblast_identity = panel({
        "DCN": 0.32, "LUM": 0.28, "DPT": 0.12,
        "COL6A1": 0.10, "COL6A2": 0.08, "PDGFRA": 0.10,
    })
    evidence(fibroblast_identity, 0.40, 3.50, (0.00, 0.85, 0.00))

    fibrillar_matrix = panel({
        "COL1A1": 0.25, "COL1A2": 0.25, "COL3A1": 0.22,
        "COL5A1": 0.10, "COL5A2": 0.08, "COL6A3": 0.10,
    })
    evidence(fibrillar_matrix, 0.60, 4.20, (0.00, 0.60, 0.00))

    activated_fibroblasts = panel({
        "POSTN": 0.20, "COL11A1": 0.18, "CTHRC1": 0.18,
        "FAP": 0.12, "ASPN": 0.10, "MMP11": 0.10, "AEBP1": 0.12,
    })
    evidence(activated_fibroblasts, 0.60, 3.00, (0.00, 0.25, 0.00))

    stromal_support = panel({
        "FBLN1": 0.25, "MFAP4": 0.18, "MFAP5": 0.15,
        "COL14A1": 0.12, "FBN1": 0.12, "C7": 0.08, "CFD": 0.10,
    })
    evidence(stromal_support, 0.60, 3.00, (0.00, 0.20, 0.00))

    contractile_stroma = panel({
        "TAGLN": 0.25, "ACTA2": 0.25, "MYL9": 0.12,
        "MYH11": 0.12, "RGS5": 0.14, "NOTCH3": 0.12,
    })
    evidence(contractile_stroma, 0.70, 3.00, (0.00, 0.25, 0.00))

    endothelium = panel({
        "PECAM1": 0.22, "VWF": 0.22, "CDH5": 0.16,
        "EMCN": 0.10, "PLVAP": 0.12, "RAMP2": 0.10, "ESAM": 0.08,
    })
    evidence(endothelium, 0.65, 3.00, (0.00, 0.25, 0.00))

    t_cells = panel({
        "CD3D": 0.22, "CD3E": 0.22, "CD3G": 0.10, "TRAC": 0.14,
        "TRBC1": 0.08, "TRBC2": 0.08, "CD2": 0.08,
        "LCK": 0.05, "CD247": 0.03,
    })
    evidence(t_cells, 0.20, 2.90, (0.00, -0.12, 1.60))

    b_cells = panel({
        "MS4A1": 0.24, "CD79A": 0.23, "CD79B": 0.18,
        "CD19": 0.08, "CD22": 0.08, "BANK1": 0.09,
        "PAX5": 0.05, "POU2AF1": 0.05,
    })
    evidence(b_cells, 0.20, 2.90, (0.00, -0.12, 1.65))

    plasma_cells = panel({
        "MZB1": 0.30, "JCHAIN": 0.30, "DERL3": 0.20, "TNFRSF17": 0.20,
    })
    evidence(plasma_cells, 0.50, 3.00, (0.00, 0.00, 0.80))

    leukocyte_support = panel({
        "PTPRC": 0.28, "CD52": 0.18, "CORO1A": 0.16,
        "LAPTM5": 0.14, "CD37": 0.14, "CD53": 0.10,
    })
    evidence(leukocyte_support, 0.50, 3.50, (0.00, 0.00, 0.50))

    lymphocyte_support = panel({
        "LTB": 0.35, "IL32": 0.25, "IL7R": 0.20, "CD7": 0.20,
    })
    evidence(lymphocyte_support, 0.70, 3.00, (0.00, 0.00, 0.20))

    cytotoxic_cells = panel({
        "NKG7": 0.32, "KLRD1": 0.18, "GNLY": 0.20,
        "GZMA": 0.15, "CCL5": 0.15,
    })
    evidence(cytotoxic_cells, 0.70, 3.00, (0.00, 0.00, 0.20))

    # Ig RNA can be extremely abundant from very few plasma cells. It supplies
    # only a small capped increment; plasma/B-cell identity carries more weight.
    immunoglobulins = panel({
        "IGKC": 0.35, "IGLC2": 0.15, "IGLC3": 0.10,
        "IGHG1": 0.15, "IGHA1": 0.10, "IGHM": 0.15,
    })
    evidence(immunoglobulins, 1.00, 4.00, (0.00, 0.00, 0.16))

    # Combined epithelial evidence adds a limited presence bonus. This helps
    # preserve the inclusive invasive-cancer label in mixed Visium spots.
    evidence(
        0.5 * keratins + 0.5 * epithelial_surface,
        1.00, 1.75, (2.00, 0.00, -0.15),
    )
    # A second epithelial route supports basal cancers with weaker luminal
    # keratins. Its small ceiling keeps it supplementary to the identity panels.
    evidence(
        0.6 * basal_keratins + 0.4 * epithelial_structure,
        1.10, 2.00, (1.30, -0.20, -0.20),
    )

    return {
        "W0": w0,
        "b": bias,
        "W1": np.stack(hidden_weights).astype(np.float32),
        "b1": np.asarray(hidden_biases, dtype=np.float32),
        "W2": np.stack(output_weights, axis=1).astype(np.float32),
    }
