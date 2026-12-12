"""Hand-specified PBMC RNA classifier; no learned parameters or data access.

The hidden units implement marker caps and one maximum over the two CD4
maturation scores. All constants below are biological heuristics.
"""

import numpy as np


def build(features, classes):
    """Return deterministic weights in the supplied gene and class order."""
    expected = {
        "B_cell", "CD14_monocyte", "NK_cell", "CD4_memory_T",
        "CD8_naive_T", "CD4_naive_T", "Treg",
    }
    if len(classes) != 7 or set(classes) != expected:
        raise ValueError("Expected the seven task classes, in any order")

    idx = {gene: position for position, gene in enumerate(features)}
    label = {name: position for position, name in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)), dtype=np.float32)
    b = np.zeros(len(classes), dtype=np.float32)

    def output(*names):
        result = np.zeros(len(classes), dtype=np.float32)
        for name in names:
            result[label[name]] = 1.0
        return result

    B = output("B_cell")
    monocyte = output("CD14_monocyte")
    NK = output("NK_cell")
    memory = output("CD4_memory_T")
    naive = output("CD4_naive_T")
    CD8 = output("CD8_naive_T")
    Treg = output("Treg")
    T = memory + naive + CD8 + Treg

    # x is already log-normalized. Caps keep very abundant transcripts from
    # overwhelming independent markers. Only these components are capped;
    # the maturation contrast below deliberately uses a linear gene program.
    caps = {
        "MS4A1": 3.5, "CD79A": 3.5, "CD79B": 3.0,
        "CD19": 2.5, "CD22": 2.5, "BANK1": 3.0,
        "LYZ": 4.0, "S100A8": 4.0, "S100A9": 4.0,
        "FCN1": 3.5, "CD14": 3.0, "VCAN": 3.0,
        "LST1": 3.0, "CTSS": 3.5, "TYROBP": 3.5,
        "FCER1G": 3.0,
        "NKG7": 4.0, "GNLY": 4.0, "KLRD1": 3.0,
        "PRF1": 3.0, "GZMB": 3.0, "CTSW": 3.0,
        "FGFBP2": 3.0, "CCL5": 3.5,
        "CD3D": 3.5, "CD3E": 3.0, "CD3G": 2.5,
        "TRAC": 3.0, "TRBC1": 2.5, "TRBC2": 2.5,
        "CD2": 3.0,
        "CD8A": 3.0, "CD8B": 2.5, "CD4": 2.5,
        "AQP3": 2.5, "CD40LG": 2.5, "IL7R": 3.0,
        "FOXP3": 2.0, "IL2RA": 2.5, "CTLA4": 2.5,
        "IKZF2": 2.5, "RTKN2": 2.5, "TIGIT": 2.5,
        "TNFRSF18": 2.5, "TNFRSF4": 2.5, "LAIR2": 2.5,
        "LRRC32": 2.5, "ENTPD1": 2.5,
    }
    cap_outputs = {}

    def add_module(markers, destinations, intercept=0.0, capped=True):
        b[:] += np.float32(intercept) * destinations
        for gene, weight in markers.items():
            if gene not in idx:
                continue
            effect = np.float32(weight) * destinations
            W0[:, idx[gene]] += effect
            if capped and gene in caps:
                if gene not in cap_outputs:
                    cap_outputs[gene] = np.zeros(len(classes), dtype=np.float32)
                cap_outputs[gene] -= effect

    # Independent B-cell receptor and B-lineage markers dominate over the
    # less specific antigen-presentation and immunoglobulin-associated genes.
    add_module({
        "CD79A": 1.30, "MS4A1": 1.10, "CD79B": 0.80,
        "CD19": 0.45, "CD22": 0.40, "BANK1": 0.55,
        "CD37": 0.25, "CD74": 0.10, "HLA-DRA": 0.10,
        "CD24": 0.25, "TCL1A": 0.20, "VPREB3": 0.25,
        "FCRLA": 0.25, "CD72": 0.20,
        "LYZ": -0.10, "LST1": -0.10,
    }, B, intercept=-1.80)

    # Classical monocytes: combine the CD14/FCN1/S100 program with a broad
    # myeloid program, since CD14 RNA itself is often undetected.
    add_module({
        "LYZ": 0.75, "S100A8": 0.55, "S100A9": 0.50,
        "FCN1": 0.75, "CD14": 0.60, "VCAN": 0.60,
        "S100A12": 0.35, "LST1": 0.50, "CTSS": 0.45,
        "TYROBP": 0.35, "FCER1G": 0.30, "CST3": 0.30,
        "LGALS3": 0.30, "SERPINA1": 0.25, "MS4A7": 0.20,
        "AIF1": 0.20, "CTSD": 0.15, "MNDA": 0.20,
    }, monocyte, intercept=-2.80)

    # NK cells have a coherent cytotoxic program without a strong TCR/CD3
    # program. CD8A is intentionally not an NK exclusion marker.
    add_module({
        "NKG7": 1.10, "GNLY": 1.10, "KLRD1": 0.70,
        "PRF1": 0.55, "GZMB": 0.45, "CTSW": 0.40,
        "CST7": 0.30, "FGFBP2": 0.50, "GZMH": 0.30,
        "KLRF1": 0.35, "CCL5": 0.20, "FCGR3A": 0.20,
        "TYROBP": 0.15, "FCER1G": 0.15,
        "CD3D": -0.60, "CD3E": -0.50, "TRAC": -0.40,
        "CD8B": -0.40,
    }, NK, intercept=-2.40)

    # The same lineage evidence supports all four T-cell classes.
    add_module({
        "CD3D": 0.95, "CD3E": 0.90, "TRAC": 0.60,
        "CD3G": 0.45, "TRBC1": 0.35, "TRBC2": 0.35,
        "CD2": 0.30, "LCK": 0.15, "CD6": 0.15, "LAT": 0.15,
        "TYROBP": -0.25, "FCER1G": -0.25, "LST1": -0.15,
        "LYZ": -0.10, "CD79A": -0.20, "MS4A1": -0.20,
    }, T, intercept=-0.50)

    # D > 0 favors naive CD4, D < 0 favors memory CD4. No gene-level PTPRC
    # weight is used: this input cannot distinguish CD45RA and CD45RO isoforms.
    maturation = {
        "CCR7": 0.55, "LEF1": 0.75, "TCF7": 0.55, "MAL": 0.65,
        "SELL": 0.20, "PIK3IP1": 0.20, "NOSIP": 0.10,
        "FHIT": 0.15, "NELL2": 0.10, "LINC00402": 0.15,
        "BACH2": 0.15, "SATB1": 0.12,
        "S100A4": -0.75, "S100A6": -0.12, "IL32": -0.18,
        "ANXA1": -0.20, "GZMK": -0.60, "KLRB1": -0.35,
        "GZMA": -0.15, "CCL5": -0.15, "LGALS1": -0.12,
        "S100A11": -0.08, "FAM129A": -0.15, "ITGB1": -0.10,
    }
    maturation_intercept = 0.80
    maturation_outputs = 0.5 * (naive - memory - CD8 - Treg)
    add_module(maturation, maturation_outputs,
               intercept=maturation_intercept, capped=False)

    # CD8B is more lineage-specific than CD8A. Modest helper-lineage
    # counterevidence limits calls caused by a lone weak CD8A transcript.
    add_module({
        "CD8A": 1.50, "CD8B": 2.40,
        "CD4": -0.70, "AQP3": -0.20,
        "CD40LG": -0.25, "IL7R": -0.15,
    }, CD8, intercept=-1.55)

    # Strong core Treg markers, corroborating regulatory markers, and reduced
    # IL7R support the CD25-high/CD127-negative protein definition. Absence of
    # IL7R alone supplies no positive evidence and cannot make a Treg call.
    add_module({
        "FOXP3": 3.00, "IL2RA": 2.00, "CTLA4": 1.80,
        "IKZF2": 1.15, "RTKN2": 1.25, "TIGIT": 0.65,
        "TNFRSF18": 0.40, "TNFRSF4": 0.35, "LAIR2": 0.25,
        "LRRC32": 0.20, "ENTPD1": 0.15,
        "IL7R": -0.65, "CD40LG": -0.25,
        "CD8A": -0.35, "CD8B": -0.55,
    }, Treg, intercept=-2.70)

    hidden_genes = sorted(cap_outputs)
    H = len(hidden_genes) + 1
    if not 1 <= H <= 64:
        raise ValueError("Hidden layer exceeds the task limit")
    W1 = np.zeros((H, len(features)), dtype=np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = np.zeros((len(classes), H), dtype=np.float32)

    # w*x - w*relu(x-cap) = w*min(x, cap), including negative w.
    for h, gene in enumerate(hidden_genes):
        W1[h, idx[gene]] = 1.0
        b1[h] = -caps[gene]
        W2[:, h] = cap_outputs[gene]

    # -D/2 + relu(D) = |D|/2. Tregs can be naive or memory, and the
    # only CD8 class should retain CD8 identity even with an effector program
    # (CD45RA-positive cells need not have a purely naive RNA profile).
    for gene, weight in maturation.items():
        if gene in idx:
            W1[-1, idx[gene]] = weight
    b1[-1] = maturation_intercept
    W2[:, -1] = CD8 + Treg

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
