import numpy as np


def build(features, classes):
    """Build a fixed, knowledge-based PBMC classifier; no fitting or I/O.

    Positive marker panels identify lineages. Bounded gene contributions
    distinguish T-cell subsets. Each cap is implemented exactly by
    min(s, limit) = s - relu(s - limit), for nonnegative expression s.
    """
    expected = {
        "B_cell", "CD14_monocyte", "NK_cell", "CD4_memory_T",
        "CD8_naive_T", "CD4_naive_T", "Treg",
    }
    if len(classes) != 7 or set(classes) != expected:
        raise ValueError("Expected the seven immune-cell classes in TASK.md")

    gene_index = {name: i for i, name in enumerate(features)}
    class_index = {name: i for i, name in enumerate(classes)}
    t_cells = ("CD4_memory_T", "CD8_naive_T", "CD4_naive_T", "Treg")
    cd4_cells = ("CD4_memory_T", "CD4_naive_T", "Treg")
    n_classes, n_genes = len(classes), len(features)
    w0 = np.zeros((n_classes, n_genes), dtype=np.float32)
    bias = np.zeros(n_classes, dtype=np.float32)
    hidden_inputs, hidden_biases, hidden_outputs = [], [], []

    def gene_vector(markers):
        vector = np.zeros(n_genes, dtype=np.float32)
        for gene, weight in markers.items():
            if gene in gene_index:
                vector[gene_index[gene]] += weight
        return vector

    def outputs(named=None, t=0.0, cd4=0.0):
        vector = np.zeros(n_classes, dtype=np.float32)
        for name in t_cells:
            vector[class_index[name]] += t
        for name in cd4_cells:
            vector[class_index[name]] += cd4
        for name, weight in (named or {}).items():
            vector[class_index[name]] += weight
        return vector

    def capped_panel(markers, limit, coefficients):
        vector = gene_vector(markers)
        if not np.any(vector) or not np.any(coefficients):
            return
        w0[:] += coefficients[:, None] * vector[None, :]
        hidden_inputs.append(vector)
        hidden_biases.append(-limit)
        hidden_outputs.append(-coefficients)

    # Comparable ceilings keep a very abundant lineage transcript from
    # overwhelming independent evidence. Core panels use lineage markers;
    # supporting panels contain less specific or less frequently detected genes.
    capped_panel(
        {"CD79A": 1.00, "CD79B": 0.75, "MS4A1": 0.85, "CD19": 0.50,
         "CD22": 0.45, "BANK1": 0.50, "CD72": 0.40, "BLK": 0.35,
         "FCRL1": 0.30},
        6.0,
        outputs({"B_cell": 1.35, "CD14_monocyte": -0.45, "NK_cell": -0.60}, t=-0.65),
    )
    capped_panel(
        {"CD74": 0.25, "HLA-DRA": 0.10, "VPREB3": 0.45, "PAX5": 0.40,
         "EBF1": 0.30, "TCL1A": 0.30, "IGHM": 0.15, "IGHD": 0.15},
        3.0, outputs({"B_cell": 0.55}),
    )
    capped_panel(
        {"LYZ": 0.55, "CD14": 0.80, "S100A8": 0.35, "S100A9": 0.40,
         "S100A12": 0.40, "FCN1": 0.70, "VCAN": 0.40,
         "LGALS3": 0.30, "CTSS": 0.20},
        6.0,
        outputs({"CD14_monocyte": 1.35, "B_cell": -0.50, "NK_cell": -0.60}, t=-0.70),
    )
    capped_panel(
        {"LST1": 0.35, "CTSD": 0.25, "MNDA": 0.35, "MS4A7": 0.35,
         "CSF1R": 0.40, "SERPINA1": 0.25, "FGL2": 0.20,
         "LILRB2": 0.25, "CFP": 0.25, "FCGR1A": 0.35},
        3.0, outputs({"CD14_monocyte": 0.65}),
    )
    capped_panel(
        {"NKG7": 0.65, "GNLY": 0.70, "PRF1": 0.35, "GZMB": 0.25,
         "FGFBP2": 0.30, "KLRD1": 0.60, "KLRF1": 0.45,
         "KLRC1": 0.30, "NCAM1": 0.35, "NCR1": 0.30},
        6.0, outputs({"NK_cell": 1.20, "B_cell": -0.15}),
    )
    capped_panel(
        {"TYROBP": 0.50, "FCER1G": 0.50, "FCGR3A": 0.25,
         "S1PR5": 0.35, "SH2D1B": 0.50, "SPON2": 0.25,
         "XCL1": 0.20, "XCL2": 0.20},
        3.0, outputs({"NK_cell": 0.85}),
    )
    capped_panel(
        {"CD3D": 0.75, "CD3E": 0.75, "CD3G": 0.45,
         "TRAC": 0.70, "TRBC1": 0.35, "TRBC2": 0.35},
        6.0,
        outputs({"B_cell": -0.35, "CD14_monocyte": -0.35, "NK_cell": -1.10}, t=1.30),
    )
    capped_panel(
        {"CD2": 0.30, "CD5": 0.30, "LCK": 0.30, "TRAT1": 0.35,
         "BCL11B": 0.30, "THEMIS": 0.20, "SKAP1": 0.20},
        3.0, outputs(t=0.65),
    )
    capped_panel(
        {"TYROBP": 0.55, "FCER1G": 0.55, "LST1": 0.20},
        3.0, outputs({"B_cell": -0.25}, t=-0.65),
    )

    # CD8B is more T-cell-specific than CD8A, which also occurs in NK cells.
    capped_panel(
        {"CD8A": 1.00, "CD8B": 1.40},
        4.5, outputs({"CD8_naive_T": 1.15}, cd4=-0.55),
    )
    # The protein CD45RA gate can include differentiated CD8 cells. Cytotoxicity
    # is therefore weak positive evidence for CD8, with TCR/innate panels above
    # doing the work of separating these cells from NK cells.
    capped_panel(
        {"CCL5": 0.45, "NKG7": 0.35, "GZMH": 0.35, "PRF1": 0.20,
         "GZMA": 0.15, "FGFBP2": 0.25, "GZMB": 0.15},
        4.0, outputs({"CD8_naive_T": 0.40}),
    )

    # Accumulate overlapping gene rules before making one cap per gene.
    # Caps around 2-3 log units preserve a few-UMI signal but limit outliers.
    gene_rules = {}
    gene_caps = {
        "CD4": 2.5, "CD8B": 2.5, "IL7R": 3.0,
        "CCR7": 3.0, "NOSIP": 2.0, "BACH2": 2.0, "SATB1": 2.0,
        "LTB": 3.0, "S100A4": 3.0, "ANXA1": 3.0,
        "IL32": 3.0, "S100A6": 3.0,
        "TIGIT": 2.0, "TNFRSF4": 2.0, "TNFRSF18": 2.0,
        "CCR4": 2.0, "FCRL3": 2.0, "DUSP4": 2.0,
        "LRRC32": 2.0, "LAIR2": 2.0, "IKZF4": 2.0,
    }

    def gene_rule(gene, coefficients):
        if gene not in gene_rules:
            gene_rules[gene] = np.zeros(n_classes, dtype=np.float32)
        gene_rules[gene] += coefficients

    gene_rule("CD4", outputs({"CD8_naive_T": -0.55}, cd4=0.40))
    gene_rule("CD8B", outputs({"NK_cell": -1.00}))
    for gene, helper, anti_cd8 in (
        ("IL7R", 0.10, -0.15), ("MAL", 0.08, -0.12),
        ("AQP3", 0.12, -0.14), ("CD40LG", 0.12, -0.20),
    ):
        gene_rule(gene, outputs({"CD8_naive_T": anti_cd8}, cd4=helper))

    # CCR7 alone also marks central memory cells. LEF1, TCF7 and MAL supply
    # additional evidence for a naive program; generic housekeeping genes get
    # only small weights. No weight is attached to total PTPRC (CD45) RNA,
    # which does not identify the RA/RO splice isoforms in this input.
    naive = {
        "CCR7": 0.35, "LEF1": 0.75, "TCF7": 0.50, "MAL": 0.40,
        "SELL": 0.25, "NOSIP": 0.10, "NELL2": 0.15,
        "PIK3IP1": 0.15, "BACH2": 0.10, "SATB1": 0.10, "LTB": 0.08,
    }
    memory = {
        "S100A4": 0.50, "ANXA1": 0.35, "IL32": 0.18, "S100A6": 0.15,
        "KLRB1": 0.35, "GZMK": 0.40, "GPR183": 0.25, "CD44": 0.15,
        "IL7R": 0.18, "CD40LG": 0.10, "RORA": 0.12,
        "CCR6": 0.12, "LGALS1": 0.12,
    }
    for gene, weight in naive.items():
        gene_rule(gene, outputs({"CD4_naive_T": 0.85 * weight,
                                 "CD4_memory_T": -0.85 * weight,
                                 "CD8_naive_T": 0.50 * weight}))
    for gene, weight in memory.items():
        gene_rule(gene, outputs({"CD4_memory_T": 0.85 * weight,
                                 "CD4_naive_T": -0.85 * weight,
                                 "CD8_naive_T": -0.10 * weight}))

    # Regulatory identity is independent of naive/memory state. FOXP3 and
    # IL2RA receive the largest weights, with several independent substitutes
    # for RNA dropout. Low IL7R supports the protein-defined CD127-negative gate.
    regulatory = {
        "FOXP3": 1.80, "IL2RA": 1.40, "CTLA4": 1.00,
        "IKZF2": 0.55, "RTKN2": 0.60, "TIGIT": 0.30,
        "TNFRSF4": 0.20, "TNFRSF18": 0.25, "CCR4": 0.12,
        "FCRL3": 0.20, "DUSP4": 0.18, "LRRC32": 0.20,
        "LAIR2": 0.15, "IKZF4": 0.15,
        "IL7R": -0.80, "CD40LG": -0.15,
    }
    for gene, weight in regulatory.items():
        gene_rule(gene, outputs({"Treg": weight}))

    for gene, coefficients in gene_rules.items():
        capped_panel({gene: 1.0}, gene_caps.get(gene, 2.5), coefficients)

    # A modest coexpression bonus: min(A, B) = A - relu(A - B).
    # Neither a lone activation marker nor a lone weak supporting marker
    # receives this bonus. The main gene effects above remain individually capped.
    a = gene_vector({"FOXP3": 1.0, "IL2RA": 0.8})
    supporting = gene_vector({"CTLA4": 1.0, "IKZF2": 0.6, "RTKN2": 0.6})
    bonus = outputs({"Treg": 0.35})
    w0[:] += bonus[:, None] * a[None, :]
    hidden_inputs.append(a - supporting)
    hidden_biases.append(0.0)
    hidden_outputs.append(-bonus)

    # These are hand-set offsets, not estimated class frequencies. In
    # particular, the rare Treg class is not given its log-frequency penalty.
    for name, value in {
        "B_cell": -0.20, "CD14_monocyte": 0.00, "NK_cell": -0.20,
        "CD4_memory_T": 0.10, "CD8_naive_T": -0.60,
        "CD4_naive_T": 0.00, "Treg": -2.00,
    }.items():
        bias[class_index[name]] = value

    if not 1 <= len(hidden_inputs) <= 64:
        raise ValueError("Hidden-layer size must be between 1 and 64")
    return {
        "W0": w0,
        "b": bias,
        "W1": np.stack(hidden_inputs).astype(np.float32),
        "b1": np.asarray(hidden_biases, dtype=np.float32),
        "W2": np.stack(hidden_outputs, axis=1).astype(np.float32),
    }
