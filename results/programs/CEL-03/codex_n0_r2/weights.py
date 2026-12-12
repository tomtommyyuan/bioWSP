"""Hand-written PBMC RNA classifier; no fitted parameters or data access."""

import numpy as np


def build(features, classes):
    """Return a deterministic linear model with capped-marker corrections.

    All coefficients below are biological judgments in log-normalized RNA
    units. The ReLU layer caps individual markers, adds a bounded naive
    program bonus, and discounts regulatory calls lacking core markers.
    """
    expected = {
        "B_cell", "CD14_monocyte", "NK_cell", "CD4_memory_T",
        "CD8_naive_T", "CD4_naive_T", "Treg",
    }
    if len(classes) != 7 or set(classes) != expected:
        raise ValueError("Expected the seven immune-cell classes in TASK.md")
    gene_index = {gene: i for i, gene in enumerate(features)}
    class_index = {name: i for i, name in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)), dtype=np.float32)
    b = np.zeros(len(classes), dtype=np.float32)

    def add(name, markers, scale=1.0):
        row = class_index[name]
        for gene, coefficient in markers.items():
            column = gene_index.get(gene)
            if column is not None:
                W0[row, column] += scale * coefficient

    # Coherent lineage evidence, with smaller penalties for rival lineages.
    # Immunoglobulin transcripts are omitted because ambient RNA can carry
    # them into unrelated cells. HLA-II alone is also insufficient for B cells.
    add("B_cell", {
        "MS4A1": 1.15, "CD79A": 1.00, "CD79B": 0.85, "CD19": 0.80,
        "CD22": 0.40, "BANK1": 0.35, "BLK": 0.35, "PAX5": 0.35,
        "FCRL1": 0.25, "SPIB": 0.20, "TCL1A": 0.20,
        "CD74": 0.25, "HLA-DRA": 0.15, "CD37": 0.10,
        "CD3D": -0.35, "CD3E": -0.35, "TRAC": -0.40,
        "LYZ": -0.30, "LST1": -0.35, "NKG7": -0.25, "GNLY": -0.25,
    })
    b[class_index["B_cell"]] = -1.50

    add("CD14_monocyte", {
        "CD14": 1.00, "LYZ": 0.70, "LST1": 0.80, "FCN1": 0.80,
        "S100A8": 0.60, "S100A9": 0.55, "S100A12": 0.35,
        "CTSS": 0.35, "TYROBP": 0.35, "FCER1G": 0.20, "VCAN": 0.30,
        "LGALS3": 0.25, "AIF1": 0.20, "MNDA": 0.20, "CSF1R": 0.20,
        "SERPINA1": 0.20, "CTSD": 0.15, "MS4A7": 0.20,
        "CD79A": -0.30, "MS4A1": -0.30,
        "CD3D": -0.45, "CD3E": -0.45, "TRAC": -0.45,
        "NKG7": -0.15, "GNLY": -0.30,
    })
    b[class_index["CD14_monocyte"]] = -1.80

    add("NK_cell", {
        "NKG7": 0.90, "GNLY": 0.95, "KLRD1": 0.90, "KLRF1": 0.65,
        "NCR1": 0.45, "NCAM1": 0.55, "PRF1": 0.40,
        "GZMB": 0.30, "GZMH": 0.25, "CTSW": 0.20, "FGFBP2": 0.25,
        "FCGR3A": 0.20, "TYROBP": 0.15, "FCER1G": 0.15,
        "XCL1": 0.20, "XCL2": 0.20,
        "TRAC": -0.80, "CD3D": -0.70, "CD3E": -0.70, "CD3G": -0.30,
        "TRBC1": -0.20, "TRBC2": -0.20,
        "CD79A": -0.50, "MS4A1": -0.50, "CD14": -0.60,
        "LYZ": -0.25, "FCN1": -0.45, "S100A8": -0.30,
        "S100A9": -0.20, "LST1": -0.15,
    })
    b[class_index["NK_cell"]] = -1.80

    t_lineage = {
        "TRAC": 0.80, "CD3D": 0.85, "CD3E": 0.85, "CD3G": 0.45,
        "TRBC1": 0.25, "TRBC2": 0.25, "CD2": 0.20, "LCK": 0.15,
        "TRAT1": 0.15, "BCL11B": 0.15,
        "CD79A": -0.55, "MS4A1": -0.55, "CD79B": -0.20,
        "LYZ": -0.25, "LST1": -0.35, "S100A8": -0.25,
        "S100A9": -0.20, "TYROBP": -0.30, "FCER1G": -0.20,
        "GNLY": -0.15,
    }
    t_classes = ("CD4_memory_T", "CD8_naive_T", "CD4_naive_T", "Treg")
    for name in t_classes:
        add(name, t_lineage)
        b[class_index[name]] = -1.00

    # CD4 RNA is often sparse. CD8B is more T-cell-specific than CD8A,
    # which is also expressed by NK cells.
    cd4_identity = {"CD4": 0.55, "CD8A": -0.65, "CD8B": -1.00}
    for name in ("CD4_memory_T", "CD4_naive_T", "Treg"):
        add(name, cd4_identity)
    add("CD8_naive_T", {"CD8A": 1.25, "CD8B": 1.65, "CD4": -0.60,
                        "NELL2": 0.10})

    # Gene-level PTPRC cannot identify the CD45RA/RO splice isoforms.
    # These distributed programs instead approximate naive/memory state.
    naive = {
        "LEF1": 0.85, "TCF7": 0.55, "CCR7": 0.45, "SELL": 0.20,
        "MAL": 0.40, "LRRN3": 0.35, "PIK3IP1": 0.12,
        "NOSIP": 0.08, "FHIT": 0.08, "BACH2": 0.08,
    }
    memory = {
        "S100A4": 0.42, "AQP3": 0.48, "IL7R": 0.18, "GZMK": 0.42,
        "KLRB1": 0.42, "ANXA1": 0.25, "GPR183": 0.20, "RORA": 0.16,
        "IL32": 0.13, "S100A6": 0.06, "CD44": 0.10, "CCL5": 0.18,
    }
    add("CD4_naive_T", naive)
    add("CD4_naive_T", memory, -0.55)
    add("CD4_memory_T", memory)
    add("CD4_memory_T", naive, -0.45)
    b[class_index["CD4_memory_T"]] -= 0.35

    # The protein CD8+ RA+ RO- gate can include RA-reexpressing effectors.
    # Preserve a CD8 call when cytotoxicity accompanies T-lineage evidence.
    add("CD8_naive_T", naive, 0.70)
    add("CD8_naive_T", memory, 0.10)
    add("CD8_naive_T", {
        "NKG7": 0.30, "CCL5": 0.25, "GZMH": 0.22,
        "PRF1": 0.18, "CTSW": 0.12, "FGFBP2": 0.10,
    })
    b[class_index["CD8_naive_T"]] -= 0.95

    # Regulatory cells can be naive or memory. Activation markers alone
    # receive modest weights; FOXP3, IL2RA and a broader regulatory program
    # supply positive evidence, while IL7R opposes the CD127-low definition.
    add("Treg", naive, 0.40)
    add("Treg", memory, 0.45)
    add("Treg", {
        "FOXP3": 2.15, "IL2RA": 1.30, "CTLA4": 1.20, "IKZF2": 0.80,
        "RTKN2": 1.00, "TIGIT": 0.45, "TNFRSF4": 0.40,
        "TNFRSF18": 0.50, "LRRC32": 0.25, "IKZF4": 0.30,
        "CCR8": 0.20, "LAYN": 0.15, "ENTPD1": 0.12,
        "LAIR2": 0.30, "IL7R": -0.80,
    })
    b[class_index["Treg"]] -= 3.00

    # For nonnegative x, x - relu(x-cap) = min(x, cap). Applying the
    # correction to the entire output column caps positive AND negative
    # evidence consistently, using one hidden unit per marker.
    caps = {
        "CD79A": 3.0, "CD79B": 2.5, "MS4A1": 3.0, "CD19": 2.5,
        "CD74": 3.0, "LYZ": 3.5, "LST1": 3.0, "S100A8": 3.0,
        "S100A9": 3.5, "S100A12": 3.0, "FCN1": 3.0, "CD14": 3.0,
        "CTSS": 3.0, "TYROBP": 3.0, "FCER1G": 2.5,
        "NKG7": 3.0, "GNLY": 3.0, "KLRD1": 2.5, "PRF1": 2.5,
        "CCL5": 3.0, "CD3D": 2.5, "CD3E": 2.5, "TRAC": 2.5,
        "CD3G": 2.5, "TRBC1": 2.5, "TRBC2": 2.5,
        "CD4": 2.5, "CD8A": 2.5, "CD8B": 2.5,
        "LEF1": 2.5, "TCF7": 2.5, "CCR7": 2.5, "SELL": 2.5,
        "MAL": 2.5, "LRRN3": 2.0, "IL7R": 3.0, "AQP3": 2.5,
        "S100A4": 3.0, "GZMK": 2.5, "KLRB1": 2.5, "ANXA1": 3.0,
        "FOXP3": 2.5, "IL2RA": 2.5, "CTLA4": 2.0, "IKZF2": 2.0,
        "RTKN2": 2.0, "TIGIT": 2.0, "TNFRSF4": 2.0, "TNFRSF18": 2.0,
        "S100A6": 3.0, "IL32": 3.0, "GPR183": 2.5, "RORA": 2.5,
        "KLRF1": 2.5, "GZMB": 2.5, "GZMH": 2.5, "CTSW": 2.5,
        "FGFBP2": 3.0, "HLA-DRA": 2.5, "VCAN": 3.0,
    }
    hidden_rows = []
    hidden_biases = []
    output_columns = []

    def hidden(markers, bias, outputs):
        row = np.zeros(len(features), dtype=np.float32)
        for gene, coefficient in markers.items():
            column = gene_index.get(gene)
            if column is not None:
                row[column] = coefficient
        hidden_rows.append(row)
        hidden_biases.append(bias)
        output_columns.append(outputs)

    for gene, cap in caps.items():
        column = gene_index.get(gene)
        if column is not None:
            hidden({gene: 1.0}, -cap, -W0[:, column].copy())

    # Bounded bonus for a coherent naive program. This is a separate
    # aggregate of the raw input, not a second hidden layer.
    naive_core = {"LEF1": 1.0, "TCF7": 0.6, "CCR7": 0.4,
                  "MAL": 0.5, "LRRN3": 0.4}
    bonus = np.zeros(len(classes), dtype=np.float32)
    bonus[class_index["CD4_naive_T"]] = 0.45
    bonus[class_index["CD8_naive_T"]] = 0.30
    bonus[class_index["Treg"]] = 0.15
    hidden(naive_core, -2.0, bonus)
    hidden(naive_core, -4.0, -bonus)

    # A soft discount for Treg candidates with little core evidence.
    # Multiple alternative markers can remove it; FOXP3 is not mandatory.
    discount = np.zeros(len(classes), dtype=np.float32)
    discount[class_index["Treg"]] = -1.20
    hidden({"FOXP3": -1.0, "IL2RA": -1.0, "CTLA4": -0.6,
            "IKZF2": -0.5, "RTKN2": -0.7}, 1.0, discount)

    if not 1 <= len(hidden_rows) <= 64:
        raise ValueError("Hidden layer exceeds the task's allowed size")
    return {
        "W0": W0,
        "b": b,
        "W1": np.stack(hidden_rows),
        "b1": np.asarray(hidden_biases, dtype=np.float32),
        "W2": np.stack(output_columns, axis=1),
    }
