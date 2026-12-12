"""Hand-specified PBMC RNA classifier; no learned parameters or data access.

Expression units are log1p(counts per 10,000). Positive marker panels establish
lineage; an independent naive/memory axis and CD8/regulatory evidence resolve
T cells. A single ReLU layer implements marker saturation and a state maximum.
"""

import numpy as np


def build(features, classes):
    idx = {gene: i for i, gene in enumerate(features)}
    class_idx = {name: i for i, name in enumerate(classes)}
    expected = (
        "B_cell", "CD14_monocyte", "NK_cell", "CD4_memory_T",
        "CD8_naive_T", "CD4_naive_T", "Treg",
    )
    if len(classes) != 7 or set(classes) != set(expected):
        raise ValueError("Expected the seven immune-cell classes from TASK.md")

    n = len(features)
    w0 = np.zeros((7, n), dtype=np.float64)
    bias = np.zeros(7, dtype=np.float64)
    hidden_weights, hidden_biases, hidden_outputs = [], [], []

    def gene_vector(panel):
        vector = np.zeros(n, dtype=np.float64)
        for gene, weight in panel.items():
            if gene in idx:
                vector[idx[gene]] += weight
        return vector

    def class_vector(effects):
        vector = np.zeros(7, dtype=np.float64)
        for name, weight in effects.items():
            vector[class_idx[name]] = weight
        return vector

    def hidden(vector, intercept, effects):
        hidden_weights.append(vector.copy())
        hidden_biases.append(float(intercept))
        hidden_outputs.append(class_vector(effects))

    def panel_effect(panel, effects, cap=None):
        """Add effects * min(panel @ x, cap), or a linear panel if uncapped.

        Capped panels have nonnegative gene weights and nonnegative inputs.
        The identity z - relu(z - cap) gives exact saturation in one layer.
        """
        vector = gene_vector(panel)
        output = class_vector(effects)
        w0[:] += output[:, None] * vector[None, :]
        if cap is not None:
            hidden(vector, -cap, {name: -value for name, value in effects.items()})

    def marker(gene, weight, cap, effects):
        panel_effect({gene: 1.0}, {name: weight * value for name, value in effects.items()}, cap)

    t_classes = ("CD4_memory_T", "CD8_naive_T", "CD4_naive_T", "Treg")

    # Antagonistic lineage panels reduce errors from shared immune transcripts,
    # ambient RNA, and NK-like cytotoxic T-cell expression.
    t_effects = {name: 1.0 for name in t_classes}
    t_effects.update({"B_cell": -0.35, "CD14_monocyte": -0.25, "NK_cell": -0.75})
    b_effects = {name: -0.45 for name in t_classes}
    b_effects.update({"B_cell": 1.0, "CD14_monocyte": -0.25, "NK_cell": -0.25})
    mono_effects = {name: -0.40 for name in t_classes}
    mono_effects.update({"B_cell": -0.20, "CD14_monocyte": 1.0, "NK_cell": -0.35})
    nk_effects = {name: -0.10 for name in t_classes}
    nk_effects.update({"NK_cell": 1.0})

    # TCR complex: several independent transcripts survive single-cell dropout.
    for gene, weight, cap in (
        ("CD3D", 0.80, 3.0), ("CD3E", 0.80, 3.0),
        ("TRAC", 0.65, 3.0), ("CD3G", 0.45, 2.5),
    ):
        marker(gene, weight, cap, t_effects)
    panel_effect({"TRBC1": 0.40, "TRBC2": 0.40}, t_effects, cap=1.4)
    panel_effect({"TRAT1": 0.40, "BCL11B": 0.40}, t_effects, cap=1.2)
    panel_effect({"CD2": 0.20, "LCK": 0.20}, t_effects, cap=0.8)

    # B-cell identity is primarily receptor machinery, with modest support
    # from antigen presentation, which is also present in myeloid cells.
    for gene, weight, cap in (
        ("MS4A1", 1.20, 3.5), ("CD79A", 1.25, 3.5),
        ("CD79B", 0.80, 3.0), ("TCL1A", 0.30, 2.5),
    ):
        marker(gene, weight, cap, b_effects)
    panel_effect({
        "CD19": 0.75, "CD22": 0.50, "BANK1": 0.40, "BLK": 0.45,
        "PAX5": 0.40, "FCRL1": 0.45, "CD72": 0.30, "VPREB3": 0.30,
    }, b_effects, cap=4.0)
    panel_effect({"CD74": 0.20, "HLA-DRA": 0.10, "CD37": 0.15}, b_effects, cap=1.8)

    # Classical monocytes: FCN1/CD14 and inflammatory/myeloid programs.
    for gene, weight, cap in (
        ("LYZ", 0.65, 4.0), ("FCN1", 0.80, 3.0),
        ("CD14", 0.95, 2.5), ("LST1", 0.55, 3.0),
    ):
        marker(gene, weight, cap, mono_effects)
    panel_effect({"S100A8": 0.40, "S100A9": 0.40}, mono_effects, cap=3.2)
    panel_effect({
        "S100A12": 0.40, "VCAN": 0.45, "MNDA": 0.40,
        "SERPINA1": 0.35, "MS4A7": 0.30, "CSF1R": 0.40,
        "LILRB2": 0.25, "CSTA": 0.30, "FPR1": 0.35,
    }, mono_effects, cap=5.0)
    panel_effect({
        "CTSS": 0.30, "AIF1": 0.25, "LGALS3": 0.25, "CTSD": 0.15,
        "TYROBP": 0.25, "FCER1G": 0.20,
    }, mono_effects, cap=3.5)

    # NK receptors and granules. TCR evidence explicitly opposes the NK logit
    # so cytotoxic CD8 cells need not be mistaken for NK cells.
    for gene, weight, cap in (
        ("GNLY", 0.95, 4.5), ("NKG7", 0.70, 4.0),
        ("KLRD1", 0.80, 2.5), ("PRF1", 0.45, 3.0),
        ("GZMB", 0.40, 3.0), ("FCGR3A", 0.35, 3.0),
        ("CTSW", 0.20, 3.0),
    ):
        marker(gene, weight, cap, nk_effects)
    panel_effect({
        "KLRF1": 0.75, "KLRC1": 0.60, "KLRC2": 0.40,
        "NCAM1": 0.65, "S1PR5": 0.45, "FGFBP2": 0.45,
        "XCL1": 0.35, "XCL2": 0.35,
    }, nk_effects, cap=4.0)
    panel_effect({"TYROBP": 0.30, "FCER1G": 0.30}, nk_effects, cap=1.05)

    # State contrast d: positive for naive, negative for memory. PTPRC is
    # deliberately absent: gene-level 3-prime counts do not resolve RA/RO.
    state_panel = {
        "LEF1": 0.72, "TCF7": 0.50, "CCR7": 0.55, "SELL": 0.35,
        "MAL": 0.55, "LRRN3": 0.55, "NOSIP": 0.18, "LDHB": 0.14,
        "PIK3IP1": 0.22, "NELL2": 0.18, "FHIT": 0.12, "TSHZ2": 0.10,
        "SATB1": 0.12, "BACH2": 0.10,
        "S100A4": -0.65, "S100A6": -0.13, "IL32": -0.23,
        "GZMK": -0.42, "CCL5": -0.25, "ANXA1": -0.23,
        "AQP3": -0.25, "KLRB1": -0.35, "LGALS1": -0.18,
        "CD44": -0.12, "GPR183": -0.18, "CCR6": -0.16,
        "CXCR3": -0.15, "FAS": -0.15,
    }
    state_intercept = 0.15
    state_effects = {
        "CD4_naive_T": 0.50, "CD4_memory_T": -0.50,
        "CD8_naive_T": -0.50, "Treg": -0.50,
    }
    panel_effect(state_panel, state_effects)
    bias += state_intercept * class_vector(state_effects)
    # -d/2 + relu(d) = max(-d/2, d/2). CD8 and regulatory identity therefore
    # compete equally against naive and memory CD4 cells. The CD8 protein
    # definition lacks CCR7, so CD45RA-positive effector cells remain eligible.
    hidden(gene_vector(state_panel), state_intercept, {"CD8_naive_T": 1.0, "Treg": 1.0})

    cd4_classes = ("CD4_naive_T", "CD4_memory_T", "Treg")
    for gene, cap, cd4_weight, cd8_weight in (
        ("CD8A", 3.0, -0.40, 1.25),
        ("CD8B", 2.5, -0.60, 1.65),
        ("CD4", 2.5, 0.25, -0.40),
        ("IL7R", 3.0, 0.08, -0.12),
    ):
        effects = {name: cd4_weight for name in cd4_classes}
        effects["CD8_naive_T"] = cd8_weight
        if gene == "IL7R":
            # Additional regulatory penalty approximates CD127 negativity.
            effects["Treg"] -= 0.45
        if gene == "CD8B":
            effects["NK_cell"] = -0.45
        panel_effect({gene: 1.0}, effects, cap=cap)
    bias[class_idx["CD8_naive_T"]] -= 1.55

    # A regulatory score must overcome a fixed threshold relative to either
    # CD4 state. Specific FOXP3 and CD25/CTLA4 evidence carry most weight;
    # activation-associated genes alone contribute much less.
    for gene, weight, cap in (
        ("FOXP3", 1.70, 2.5), ("IL2RA", 0.95, 2.5),
        ("CTLA4", 1.05, 2.5), ("IKZF2", 0.45, 2.5),
        ("RTKN2", 0.55, 2.5), ("TIGIT", 0.35, 2.5),
        ("TNFRSF18", 0.45, 2.0), ("TNFRSF4", 0.25, 2.0),
        ("LRRC32", 0.25, 2.0), ("IKZF4", 0.20, 2.0),
        ("ENTPD1", 0.15, 2.0), ("LAYN", 0.20, 2.0),
        ("FCRL3", 0.15, 2.0),
    ):
        marker(gene, weight, cap, {"Treg": 1.0})
    bias[class_idx["Treg"]] -= 2.40

    bias[class_idx["B_cell"]] -= 0.20
    bias[class_idx["CD14_monocyte"]] -= 0.10
    bias[class_idx["NK_cell"]] -= 0.20

    if not 1 <= len(hidden_weights) <= 64:
        raise ValueError("Hidden-layer size is outside the task limits")
    return {
        "W0": w0.astype(np.float32),
        "b": bias.astype(np.float32),
        "W1": np.stack(hidden_weights).astype(np.float32),
        "b1": np.asarray(hidden_biases, dtype=np.float32),
        "W2": np.stack(hidden_outputs, axis=1).astype(np.float32),
    }
