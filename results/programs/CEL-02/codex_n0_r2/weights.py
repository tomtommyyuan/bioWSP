"""Hand-specified PBMC classifier for log1p(counts per 10,000) RNA.

All coefficients are biological heuristics. There is no fitting, reference
dataset, file access, randomness, or preprocessing inside build().
"""

import numpy as np


def build(features, classes):
    """Return the linear weights and a single layer of marker hinges."""
    expected = {
        "B_cell", "CD14_monocyte", "NK_cell", "CD4_memory_T",
        "CD8_naive_T", "CD4_naive_T", "Treg",
    }
    if len(classes) != 7 or set(classes) != expected:
        raise ValueError("Expected the seven immune-cell classes in TASK.md")
    gene_index = {gene: i for i, gene in enumerate(features)}
    class_index = {name: i for i, name in enumerate(classes)}
    n_features = len(features)
    w0 = np.zeros((len(classes), n_features), dtype=np.float32)
    bias = np.zeros(len(classes), dtype=np.float32)
    hidden_rows = []
    hidden_biases = []
    output_columns = []
    t_classes = ("CD4_memory_T", "CD8_naive_T", "CD4_naive_T", "Treg")
    conventional = ("CD4_memory_T", "CD8_naive_T", "CD4_naive_T")

    def add_linear(class_name, markers):
        row = w0[class_index[class_name]]
        for gene, weight in markers.items():
            if gene in gene_index:
                row[gene_index[gene]] += weight

    def add_hidden(markers, intercept, outputs):
        row = np.zeros(n_features, dtype=np.float32)
        for gene, weight in markers.items():
            if gene in gene_index:
                row[gene_index[gene]] += weight
        column = np.zeros(len(classes), dtype=np.float32)
        for name, weight in outputs.items():
            column[class_index[name]] += weight
        hidden_rows.append(row)
        hidden_biases.append(intercept)
        output_columns.append(column)
        return len(hidden_rows) - 1

    def bounded_module(markers, intercept, lower, upper, outputs):
        # clip(z, lower, upper) = lower + relu(z-lower)-relu(z-upper).
        # Every hinge acts directly on x; modules are never stacked.
        for name, weight in outputs.items():
            bias[class_index[name]] += lower * weight
        first = add_hidden(markers, intercept - lower, outputs)
        second = add_hidden(
            markers, intercept - upper,
            {name: -weight for name, weight in outputs.items()},
        )
        return first, second

    # Broad lineage scores use several independent transcripts to tolerate
    # dropout. Abundant antigen-presentation genes receive only small weights.
    add_linear("B_cell", {
        "CD19": 1.00, "MS4A1": 0.95, "CD79A": 0.90, "CD79B": 0.60,
        "CD22": 0.55, "BANK1": 0.45, "BLK": 0.35, "FCRLA": 0.35,
        "VPREB3": 0.30, "CD37": 0.18, "CD74": 0.16, "HLA-DRA": 0.10,
        "CD3D": -0.25, "CD3E": -0.25, "TRAC": -0.20,
        "CD14": -0.25, "LYZ": -0.20, "S100A8": -0.15, "S100A9": -0.15,
        "GNLY": -0.20, "NKG7": -0.15, "KLRD1": -0.10,
    })
    bias[class_index["B_cell"]] = -1.00

    add_linear("CD14_monocyte", {
        "CD14": 0.85, "LYZ": 0.70, "S100A8": 0.50, "S100A9": 0.45,
        "S100A12": 0.35, "FCN1": 0.65, "VCAN": 0.45, "LST1": 0.45,
        "CTSS": 0.25, "TYROBP": 0.25, "FCER1G": 0.15,
        "MS4A7": 0.25, "SERPINA1": 0.25,
        "CD3D": -0.25, "CD3E": -0.25, "TRAC": -0.20,
        "CD79A": -0.25, "MS4A1": -0.25, "CD79B": -0.15,
        "GNLY": -0.20, "KLRD1": -0.10,
    })
    bias[class_index["CD14_monocyte"]] = -1.00

    add_linear("NK_cell", {
        "GNLY": 0.90, "NKG7": 0.65, "KLRD1": 0.85, "KLRF1": 0.65,
        "NCAM1": 0.70, "NCR1": 0.65, "PRF1": 0.35, "GZMB": 0.25,
        "CTSW": 0.22, "FGFBP2": 0.35, "XCL1": 0.30, "XCL2": 0.30,
        "SH2D1B": 0.50, "FCGR3A": 0.20, "FCER1G": 0.25, "TYROBP": 0.10,
        "CD3D": -0.55, "CD3E": -0.45, "TRAC": -0.40,
        "TRBC1": -0.15, "TRBC2": -0.15, "TRAT1": -0.25,
        "CD79A": -0.35, "MS4A1": -0.35, "CD79B": -0.20,
        "CD14": -0.45, "LYZ": -0.30, "S100A8": -0.20,
        "S100A9": -0.20, "FCN1": -0.25,
    })
    bias[class_index["NK_cell"]] = -1.10

    t_lineage = {
        "CD3D": 0.70, "CD3E": 0.65, "CD3G": 0.35, "TRAC": 0.55,
        "TRBC1": 0.30, "TRBC2": 0.30, "TRAT1": 0.35,
        "LCK": 0.20, "CD2": 0.15, "CD7": 0.10,
        "CD79A": -0.45, "MS4A1": -0.40, "CD79B": -0.20, "CD19": -0.25,
        "CD14": -0.45, "LYZ": -0.30, "S100A8": -0.25,
        "S100A9": -0.20, "FCN1": -0.35, "LST1": -0.20, "CTSS": -0.08,
        "GNLY": -0.55, "KLRD1": -0.35, "NKG7": -0.20,
        "FCER1G": -0.20, "TYROBP": -0.15,
    }
    for name in t_classes:
        add_linear(name, t_lineage)
    bias[class_index["CD4_memory_T"]] = 0.15

    # A single extra ReLU per lineage marker replaces x by min(x, cap).
    # This prevents an unusually abundant transcript from dominating the
    # combined evidence. Caps are on the supplied log-normalized scale.
    caps = {
        "CD19": 2.5, "MS4A1": 3.5, "CD79A": 3.5, "CD79B": 3.0,
        "CD22": 2.5, "BANK1": 2.5, "BLK": 2.5, "FCRLA": 2.5,
        "VPREB3": 2.5, "CD37": 3.0, "CD74": 4.0, "HLA-DRA": 3.5,
        "CD14": 3.0, "LYZ": 4.5, "S100A8": 4.0, "S100A9": 4.0,
        "S100A12": 3.5, "FCN1": 3.0, "VCAN": 3.0, "LST1": 3.0,
        "CTSS": 3.0, "TYROBP": 3.0, "FCER1G": 3.0,
        "MS4A7": 3.0, "SERPINA1": 3.0,
        "GNLY": 4.0, "NKG7": 4.0, "KLRD1": 3.0, "KLRF1": 2.5,
        "NCAM1": 2.5, "NCR1": 2.5, "PRF1": 3.0, "GZMB": 3.0,
        "CTSW": 3.0, "FGFBP2": 3.0, "XCL1": 2.5, "XCL2": 2.5,
        "SH2D1B": 2.5, "FCGR3A": 3.0,
        "CD3D": 3.0, "CD3E": 3.0, "CD3G": 2.5, "TRAC": 3.5,
        "TRBC1": 3.0, "TRBC2": 3.0, "TRAT1": 2.5,
        "LCK": 2.5, "CD2": 2.5, "CD7": 3.0,
    }
    for gene, cap in caps.items():
        if gene in gene_index:
            column = w0[:, gene_index[gene]]
            if np.any(column):
                add_hidden(
                    {gene: 1.0}, -cap,
                    {name: -float(column[class_index[name]]) for name in classes},
                )

    # Naive-state evidence is contrasted with memory-associated transcripts.
    # PTPRC is deliberately absent: total gene counts cannot resolve RA/RO.
    # The bounded effect allows lineage and Treg evidence to take precedence.
    naive_state = {
        "LEF1": 0.75, "CCR7": 0.55, "TCF7": 0.40, "SELL": 0.35,
        "MAL": 0.40, "NOSIP": 0.15, "PIK3IP1": 0.20,
        "NELL2": 0.15, "BACH2": 0.10,
        "S100A4": -0.50, "S100A6": -0.22, "IL32": -0.20,
        "ANXA1": -0.40, "AQP3": -0.35, "GZMK": -0.65,
        "KLRB1": -0.40, "LGALS1": -0.15, "S100A11": -0.15,
    }
    bounded_module(naive_state, 0.45, -2.2, 2.2, {
        "CD4_naive_T": 0.85, "CD4_memory_T": -0.85, "CD8_naive_T": 0.65,
    })

    # CD8B is more specific than CD8A. CD4 RNA is sparse, so its absence
    # is not a hard gate. The weak auxiliary terms resolve marginal evidence.
    cd8_identity = {
        "CD8A": 1.10, "CD8B": 1.45, "NELL2": 0.10,
        "CD4": -0.75, "CD40LG": -0.30, "IL7R": -0.12,
    }
    bounded_module(cd8_identity, -1.10, -2.0, 3.0, {
        "CD4_naive_T": -0.40, "CD4_memory_T": -0.40,
        "Treg": -0.40, "CD8_naive_T": 0.95,
    })

    # Regulatory identity: FOXP3 has the strongest individual contribution;
    # IL2RA/CTLA4 plus supporting markers also work when FOXP3 drops out.
    # IL7R is counter-evidence corresponding to the CD127-low protein gate.
    regulatory = {
        "FOXP3": 2.10, "IL2RA": 1.20, "CTLA4": 1.05,
        "IKZF2": 0.65, "RTKN2": 0.70, "TNFRSF18": 0.45,
        "TIGIT": 0.40, "TNFRSF4": 0.20, "LRRC32": 0.25,
        "ICOS": 0.15, "FCRL3": 0.15,
        "IL7R": -0.50, "CD40LG": -0.15,
    }
    _, regulatory_upper = bounded_module(
        regulatory, -2.40, -3.0, 4.0, {"Treg": 1.15},
    )
    # Only positive regulatory evidence reduces conventional T-cell scores.
    add_hidden(regulatory, -2.40, {name: -0.18 for name in conventional})
    for name in conventional:
        output_columns[regulatory_upper][class_index[name]] += 0.18

    if not 1 <= len(hidden_rows) <= 64:
        raise ValueError("Hidden layer must contain between 1 and 64 units")
    return {
        "W0": w0,
        "b": bias,
        "W1": np.stack(hidden_rows),
        "b1": np.asarray(hidden_biases, dtype=np.float32),
        "W2": np.stack(output_columns, axis=1),
    }
