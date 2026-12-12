"""Manually specified PBMC classifier; no learned parameters or data access.

Only numpy and the supplied feature/class names are used by build().  All
coefficients below are biological heuristics in log-normalized RNA units.
"""

import numpy as np


def build(features, classes):
    expected = {
        "B_cell", "CD14_monocyte", "NK_cell", "CD4_memory_T",
        "CD8_naive_T", "CD4_naive_T", "Treg",
    }
    if len(classes) != 7 or set(classes) != expected:
        raise ValueError("Expected the seven immune-cell classes from TASK.md")

    idx = {gene: i for i, gene in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    t_cells = ("CD4_memory_T", "CD8_naive_T", "CD4_naive_T", "Treg")
    cd4_cells = ("CD4_memory_T", "CD4_naive_T", "Treg")
    w0 = np.zeros((len(classes), len(features)), dtype=np.float32)
    bias = np.zeros(len(classes), dtype=np.float32)
    hidden_w, hidden_b, hidden_out = [], [], []

    def gene_vector(coefficients):
        v = np.zeros(len(features), dtype=np.float32)
        for gene, value in coefficients.items():
            if gene in idx:
                v[idx[gene]] += value
        return v

    def class_vector(coefficients):
        v = np.zeros(len(classes), dtype=np.float32)
        for name, value in coefficients.items():
            v[ci[name]] += value
        return v

    def unit(v, intercept, out):
        hidden_w.append(v.copy())
        hidden_b.append(float(intercept))
        hidden_out.append(out.copy())

    def capped_program(genes, outputs, cap):
        # For the nonnegative input, s - relu(s-cap) = min(s, cap).
        # All input coefficients of these programs are nonnegative.
        v = gene_vector(genes)
        out = class_vector(outputs)
        w0[:] += np.outer(out, v)
        unit(v, -cap, -out)

    def capped_gene(gene, coefficient, outputs, cap):
        capped_program(
            {gene: 1.0},
            {name: coefficient * value for name, value in outputs.items()},
            cap,
        )

    # Redundant lineage programs: no lineage rests on one surface-marker RNA.
    # Bounding their totals reduces the influence of transcript abundance and
    # lets a cell with several moderate markers reach full lineage support.
    capped_program(
        {
            "CD79A": 0.22, "MS4A1": 0.20, "CD79B": 0.16,
            "CD19": 0.15, "BANK1": 0.10, "CD22": 0.08,
            "CD72": 0.06, "BLK": 0.06, "FCRLA": 0.06,
            "PAX5": 0.05, "EBF1": 0.05, "VPREB3": 0.04,
        },
        {"B_cell": 8.0, "CD14_monocyte": -0.5, "NK_cell": -0.7,
         **{c: -1.5 for c in t_cells}},
        1.25,
    )
    capped_program(
        {
            "LYZ": 0.12, "S100A8": 0.10, "S100A9": 0.10,
            "CD14": 0.18, "FCN1": 0.13, "VCAN": 0.12,
            "S100A12": 0.09, "CTSS": 0.06, "LST1": 0.04,
            "MS4A7": 0.04, "LILRB2": 0.06, "CSF1R": 0.05,
            "MNDA": 0.04, "SERPINA1": 0.035,
        },
        {"CD14_monocyte": 7.5, "B_cell": -0.7, "NK_cell": -0.9,
         **{c: -1.7 for c in t_cells}},
        1.40,
    )
    capped_program(
        {
            "NKG7": 0.18, "GNLY": 0.18, "KLRD1": 0.18,
            "KLRF1": 0.18, "NCR1": 0.12, "PRF1": 0.10,
            "GZMB": 0.07, "CTSW": 0.06, "FGFBP2": 0.08,
            "KLRC1": 0.09, "KLRC2": 0.06, "XCL1": 0.04,
            "XCL2": 0.04, "S1PR5": 0.05, "NCAM1": 0.10,
        },
        {"NK_cell": 7.0, "B_cell": -0.3, "CD14_monocyte": -0.3,
         **{c: -0.6 for c in t_cells}},
        1.40,
    )
    capped_program(
        {
            "CD3D": 0.20, "CD3E": 0.22, "CD3G": 0.14,
            "TRAC": 0.15, "TRBC1": 0.10, "TRBC2": 0.10,
            "TRAT1": 0.09, "LCK": 0.05, "BCL11B": 0.07,
            "THEMIS": 0.04, "CD247": 0.03,
        },
        {"B_cell": -1.5, "CD14_monocyte": -1.5, "NK_cell": -3.8,
         **{c: 7.0 for c in t_cells}},
        1.20,
    )
    capped_program(
        {
            "FCER1G": 0.30, "TYROBP": 0.22, "SH2D1B": 0.12,
            "KLRF1": 0.12, "FCGR3A": 0.08, "LST1": 0.04,
        },
        {"NK_cell": 2.0, **{c: -1.2 for c in t_cells}},
        1.20,
    )

    bias[ci["B_cell"]] -= 0.30
    bias[ci["NK_cell"]] -= 0.50
    for c in t_cells:
        bias[ci[c]] -= 0.25

    # A differentiation contrast, not total PTPRC: gene-level RNA cannot
    # distinguish the CD45RA and CD45RO protein splice isoforms directly.
    # LEF1/TCF7/MAL carry more weight than CCR7, which memory T cells can retain.
    state = gene_vector({
        "LEF1": 0.52, "TCF7": 0.30, "CCR7": 0.25, "MAL": 0.32,
        "LRRN3": 0.22, "SELL": 0.12, "NOSIP": 0.08,
        "PIK3IP1": 0.08, "NELL2": 0.08, "TSHZ2": 0.12,
        "BACH2": 0.08, "SATB1": 0.05, "FAAH": 0.06,
        "S100A4": -0.40, "ANXA1": -0.33, "AQP3": -0.24,
        "GZMK": -0.24, "KLRB1": -0.16, "S100A6": -0.07,
        "IL32": -0.06, "CD44": -0.12, "RORA": -0.12,
        "CCL5": -0.04, "S100A11": -0.05,
    })
    state_offset, state_limit = 0.15, 2.0

    # Let d = state @ x + offset and q = clip(d, -2, 2).
    # CD4 naive receives q; CD4 memory receives -q. CD8 and Treg receive
    # abs(q), the better of those two state scores. Their identity margins
    # therefore do not depend on whether a cell is naive or differentiated.
    bias[ci["CD4_naive_T"]] -= state_limit
    for c in ("CD4_memory_T", "CD8_naive_T", "Treg"):
        bias[ci[c]] += state_limit
    unit(state, state_offset + state_limit, class_vector({
        "CD4_naive_T": 1.0, "CD4_memory_T": -1.0,
        "CD8_naive_T": -1.0, "Treg": -1.0,
    }))
    unit(state, state_offset, class_vector({
        "CD8_naive_T": 2.0, "Treg": 2.0,
    }))
    unit(state, state_offset - state_limit, class_vector({
        "CD4_naive_T": -1.0, "CD4_memory_T": 1.0,
        "CD8_naive_T": -1.0, "Treg": -1.0,
    }))

    # CD8B is more discriminative than CD8A, which NK cells can also express.
    # CD4 RNA is relatively sparse, so its absence is only weak evidence.
    cd8_out = {"CD8_naive_T": 0.65, **{c: -0.55 for c in cd4_cells}}
    capped_gene("CD8A", 0.85, cd8_out, 3.0)
    capped_gene("CD8B", 1.30, cd8_out, 2.5)
    cd4_out = {"CD8_naive_T": -0.5, **{c: 1.0 for c in cd4_cells}}
    capped_gene("CD4", 0.28, cd4_out, 2.5)
    capped_gene("ZBTB7B", 0.10, cd4_out, 2.5)
    bias[ci["CD8_naive_T"]] -= 0.95

    # Treg evidence emphasizes specific identity/CD25 markers. Weak markers
    # of activation only supplement them, and low IL7R alone is insufficient.
    treg_markers = (
        ("FOXP3", 2.10, 2.2),
        ("IL2RA", 1.10, 2.8),
        ("CTLA4", 0.85, 2.5),
        ("IKZF2", 0.60, 2.5),
        ("RTKN2", 0.65, 2.5),
        ("TIGIT", 0.25, 2.5),
        ("TNFRSF18", 0.25, 2.5),
        ("TNFRSF4", 0.18, 2.5),
        ("LRRC32", 0.25, 2.0),
        ("CCR8", 0.20, 2.0),
        ("FCRL3", 0.16, 2.0),
        ("LAYN", 0.14, 2.0),
    )
    for gene, coefficient, cap in treg_markers:
        capped_gene(gene, coefficient, {"Treg": 1.0}, cap)
    capped_gene("IL7R", 0.60, {"Treg": -1.0}, 3.0)
    bias[ci["Treg"]] -= 2.30

    # Small agreement bonus across two different Treg marker groups:
    # min(a,b) = a - relu(a-b). Either group alone gives no bonus.
    a = gene_vector({"FOXP3": 1.0, "IL2RA": 0.6})
    b = gene_vector({"CTLA4": 0.8, "RTKN2": 0.6, "IKZF2": 0.3})
    agreement_out = class_vector({"Treg": 0.40})
    w0[:] += np.outer(agreement_out, a)
    unit(a - b, 0.0, -agreement_out)

    return {
        "W0": w0,
        "b": bias,
        "W1": np.stack(hidden_w).astype(np.float32),
        "b1": np.asarray(hidden_b, dtype=np.float32),
        "W2": np.stack(hidden_out, axis=1).astype(np.float32),
    }
