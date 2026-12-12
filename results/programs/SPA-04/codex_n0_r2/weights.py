import numpy as np


# Relative weights within each panel express marker specificity. These are
# biological choices, not estimates from expression data. A panel is a weighted
# mean on the supplied log1p(CP10K) scale; unlisted genes receive zero weight.
PANELS = {
    "epithelial": {
        "KRT8": 1.2, "KRT18": 1.2, "KRT19": 1.1, "KRT7": 0.6,
        "EPCAM": 1.0, "MUC1": 0.7, "TACSTD2": 0.7,
    },
    "junction": {
        "ELF3": 1.2, "CLDN3": 0.8, "CLDN4": 1.0, "CLDN7": 0.8,
        "CDH1": 0.6, "DSP": 0.8, "MAL2": 0.7, "FXYD3": 0.8,
        "S100A14": 0.7, "GRHL2": 0.4, "LAD1": 0.4, "PERP": 0.6,
    },
    "luminal": {
        "AGR2": 1.0, "AGR3": 0.7, "FOXA1": 0.6, "GATA3": 0.5,
        "ESR1": 0.4, "TFF1": 0.6, "TFF3": 0.8, "SCGB2A2": 0.6,
        "SCGB1D2": 0.4, "PIP": 0.4, "AZGP1": 0.4, "ANXA9": 0.4,
    },
    "basal": {
        "KRT5": 1.0, "KRT14": 1.0, "KRT17": 1.0, "KRT6A": 0.7,
        "KRT6B": 0.4, "KRT16": 0.5, "KRT15": 0.5, "SFN": 0.5,
        "TP63": 0.3,
    },
    "fibroblast": {
        "DCN": 1.2, "LUM": 1.1, "COL1A1": 1.0, "COL1A2": 1.0,
        "COL3A1": 0.8, "DPT": 0.35, "PDGFRA": 0.30,
        "COL6A1": 0.45, "COL6A2": 0.35, "FBLN1": 0.35,
        "C1S": 0.30, "C1R": 0.20,
    },
    "matrix": {
        "COL5A1": 0.7, "COL5A2": 0.7, "COL6A3": 0.9,
        "COL12A1": 0.6, "COL14A1": 0.4, "SPARC": 0.7,
        "BGN": 0.6, "FN1": 0.5, "FBLN2": 0.4, "MFAP4": 0.4,
        "COL15A1": 0.4, "COL4A1": 0.25, "COL4A2": 0.25,
        "CCDC80": 0.5, "FSTL1": 0.5, "AEBP1": 0.4,
        "ISLR": 0.3, "SFRP2": 0.3,
    },
    "vascular": {
        "PECAM1": 1.0, "VWF": 1.0, "CDH5": 0.9, "EMCN": 0.5,
        "KDR": 0.4, "RAMP2": 0.7, "PLVAP": 0.6,
        "CLEC14A": 0.5, "ESAM": 0.4, "ACKR1": 0.3,
    },
    "mural": {
        "ACTA2": 0.8, "TAGLN": 0.8, "MYL9": 0.6, "RGS5": 0.8,
        "PDGFRB": 0.7, "MCAM": 0.4, "CSPG4": 0.3,
    },
    "pan_lymph": {
        "CD52": 1.0, "CORO1A": 1.0, "PTPRC": 0.8, "CD53": 0.6,
        "CD37": 0.9, "LTB": 0.8, "CD48": 0.6, "RAC2": 0.5,
        "ARHGAP9": 0.4, "IL32": 0.5, "LAPTM5": 0.6,
    },
    "t_cell": {
        "CD3D": 1.1, "CD3E": 1.0, "TRAC": 1.0, "CD2": 0.8,
        "CD3G": 0.6, "TRBC1": 0.4, "TRBC2": 0.4,
        "CD247": 0.4, "LCK": 0.4, "TRAT1": 0.2,
    },
    "b_cell": {
        "CD79A": 1.2, "CD79B": 0.9, "MS4A1": 1.1, "CD19": 0.35,
        "CD22": 0.35, "BANK1": 0.5, "POU2AF1": 0.5,
        "BLK": 0.25, "FCRLA": 0.25,
    },
    "plasma": {
        "MZB1": 0.28, "JCHAIN": 0.26, "DERL3": 0.18,
        "TNFRSF17": 0.12, "IGKC": 0.08, "IGLC2": 0.04,
        "IGLC3": 0.04,
    },
    "cytotoxic": {
        "NKG7": 1.0, "CCL5": 0.8, "CTSW": 0.8, "KLRD1": 0.5,
        "GNLY": 0.5, "CD7": 0.5,
    },
    "myeloid": {
        "LST1": 1.0, "TYROBP": 0.9, "FCER1G": 0.8, "AIF1": 0.7,
        "C1QA": 0.6, "C1QB": 0.6, "C1QC": 0.6, "CD163": 0.5,
        "MS4A7": 0.5,
    },
}


def build(features, classes):
    """Build a deterministic, hand-specified compartment classifier.

    There is no training, randomness, file access, or preprocessing of the
    input. All cutoffs below are in weighted-mean log1p(CP10K) units, except
    the explicitly per-gene caps. Logits are evidence scores, not calibrated
    probabilities. Features and output classes are addressed by name.
    """
    if len(classes) != 3 or set(classes) != {
        "invasive_cancer", "stroma", "lymphocytes"
    }:
        raise ValueError("Expected the three compartment classes from TASK.md")
    if len(set(features)) != len(features):
        raise ValueError("Gene names must be unique")

    idx = {gene: i for i, gene in enumerate(features)}
    class_idx = {label: i for i, label in enumerate(classes)}
    n = len(features)

    def panel(name):
        genes = PANELS[name]
        v = np.zeros(n, dtype=np.float32)
        # Keep the biological scale fixed if a marker is unavailable; its
        # contribution is zero rather than inflating the remaining markers.
        denominator = float(sum(genes.values()))
        for gene, weight in genes.items():
            if gene in idx:
                v[idx[gene]] = weight / denominator
        return v

    p = {name: panel(name) for name in PANELS}
    W0 = np.zeros((3, n), dtype=np.float32)
    b = np.zeros(3, dtype=np.float32)
    cancer = class_idx["invasive_cancer"]
    stroma = class_idx["stroma"]
    lymph = class_idx["lymphocytes"]

    # A modest cancer preference resolves uninformative inputs. Relatively
    # strong epithelial evidence also reflects the inclusion of mixed
    # cancer/stroma and cancer/lymphocyte spots in invasive_cancer.
    b[cancer], b[stroma], b[lymph] = 0.45, 0.10, -0.65
    W0[cancer] = 2.25 * p["epithelial"] + 0.55 * p["junction"]
    W0[stroma] = (
        1.35 * p["fibroblast"] + 0.65 * p["matrix"]
        + 0.55 * p["vascular"] + 0.35 * p["mural"]
    )
    W0[lymph] = 1.15 * (p["pan_lymph"] + p["t_cell"] + p["b_cell"])

    hidden_rows, hidden_bias, hidden_outputs = [], [], []

    def hinge(vector, threshold, output):
        hidden_rows.append(np.asarray(vector, dtype=np.float32).copy())
        hidden_bias.append(-float(threshold))
        hidden_outputs.append(np.asarray(output, dtype=np.float32).copy())

    def effect(label, strength):
        out = np.zeros(3, dtype=np.float32)
        out[class_idx[label]] = strength
        return out

    def bounded_panel(name, low, high, label, strength):
        # strength * clip(panel(x) - low, 0, high - low), exactly
        # representable with two units in the single allowed hidden layer.
        out = effect(label, strength)
        hinge(p[name], low, out)
        hinge(p[name], high, -out)

    # Limit abundant individual transcripts in the linear scores. These
    # corrections implement w * min(x_gene, cap) on nonnegative inputs.
    # Panel-level hidden features below use the original input directly.
    caps = {
        **dict.fromkeys(
            ("KRT8", "KRT18", "KRT19", "KRT7", "EPCAM", "MUC1", "TACSTD2"),
            4.2,
        ),
        **dict.fromkeys(("CLDN3", "CLDN4", "CLDN7", "FXYD3", "S100A14"), 3.8),
        **dict.fromkeys(("DCN", "LUM", "COL1A1", "COL1A2", "COL3A1"), 4.3),
        **dict.fromkeys(("SPARC", "BGN", "FN1", "COL6A3"), 4.0),
        **dict.fromkeys(("CD52", "CD37", "LTB", "IL32", "LAPTM5"), 3.5),
    }
    for gene, cap in caps.items():
        if gene in idx:
            j = idx[gene]
            row = np.zeros(n, dtype=np.float32)
            row[j] = 1.0
            hinge(row, cap, -W0[:, j])

    # Both ER-associated and basal keratin programs can support carcinoma.
    # Thresholds suppress weak background; upper bounds prevent a very
    # abundant secretory transcript from supplying unlimited evidence.
    bounded_panel("epithelial", 0.75, 2.75, "invasive_cancer", 0.50)
    bounded_panel("luminal", 0.40, 2.40, "invasive_cancer", 0.70)
    bounded_panel("basal", 0.35, 2.35, "invasive_cancer", 0.90)
    bounded_panel("fibroblast", 0.75, 2.75, "stroma", 0.30)

    # The T/B component is 1.70*max(T,B) + 0.60*min(T,B). A T-rich
    # aggregate need not express B markers, or vice versa; mixed TLS get
    # additional, smaller credit for their second lymphocyte lineage.
    difference = p["t_cell"] - p["b_cell"]
    out = effect("lymphocytes", 0.55)
    hinge(difference, 0.0, out)
    hinge(-difference, 0.0, out)

    # Plasma cells lose many mature B-cell markers. Secretory machinery
    # carries 84% of this panel, so immunoglobulin expression alone has
    # little influence. Cytotoxic genes provide only secondary evidence.
    bounded_panel("plasma", 0.50, 2.80, "lymphocytes", 1.25)
    bounded_panel("cytotoxic", 0.60, 2.60, "lymphocytes", 0.35)

    # Leukocyte markers also occur in tumour-associated macrophages.
    # Discount a myeloid-dominated signal, allowing macrophages to coexist
    # with genuine T/B aggregates without automatically suppressing them.
    myeloid_excess = p["myeloid"] - 0.8 * (p["t_cell"] + p["b_cell"])
    hinge(myeloid_excess, 0.45, effect("lymphocytes", -0.65))

    if not 1 <= len(hidden_rows) <= 64:
        raise ValueError("Hidden layer exceeds the task's size limit")
    return {
        "W0": W0,
        "b": b,
        "W1": np.stack(hidden_rows),
        "b1": np.asarray(hidden_bias, dtype=np.float32),
        "W2": np.stack(hidden_outputs, axis=1),
    }
