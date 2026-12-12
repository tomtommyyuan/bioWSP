import numpy as np


def build(features, classes):
    """Build a fixed, hand-specified immune-cell marker classifier.

    No expression data, fitted parameters, random numbers, or external resources
    are used. Each hidden unit limits the contribution of a marker or program:
    min(s, limit) = s - relu(s - limit), for nonnegative expression score s.
    """
    gene_index = {gene: i for i, gene in enumerate(features)}
    class_index = {label: i for i, label in enumerate(classes)}
    B, M, P, NK = 'B_cell', 'CD14_monocyte', 'CD34_progenitor', 'NK_cell'
    TM, T8, T4, TR = 'CD4_memory_T', 'CD8_naive_T', 'CD4_naive_T', 'Treg'
    expected = {B, M, P, NK, TM, T8, T4, TR}
    if len(classes) != 8 or set(classes) != expected:
        raise ValueError('Expected the eight purified populations from TASK.md')

    w0 = np.zeros((len(classes), len(features)), dtype=np.float32)
    bias = np.zeros(len(classes), dtype=np.float32)
    hidden_rows, hidden_bias, output_columns = [], [], []

    # These are decision offsets, not measured population frequencies. The
    # regulatory class needs positive evidence; a sparse resting T profile can
    # default to CD4 naive when subtype-specific transcripts are missing.
    offsets = {B: -1.0, M: -1.0, P: -1.0, NK: -1.0,
               TM: -0.5, T8: 0.0, T4: 1.0, TR: -1.5}
    for label, value in offsets.items():
        bias[class_index[label]] = value

    def program(markers, limit, effects):
        """Add effects[label] * min(sum(markers[g] * x[g]), limit)."""
        row = np.zeros(len(features), dtype=np.float32)
        for gene, weight in markers.items():
            if gene in gene_index:
                row[gene_index[gene]] += weight
        if not np.any(row):
            return
        effect = np.zeros(len(classes), dtype=np.float32)
        for label, value in effects.items():
            effect[class_index[label]] = value
        w0[:] += effect[:, None] * row[None, :]
        hidden_rows.append(row)
        hidden_bias.append(-limit)
        output_columns.append(-effect)

    def marker(gene, limit, effects):
        program({gene: 1.0}, limit, effects)

    # Broad lineages. Specific receptors and lineage-restricted genes carry
    # more weight than shared antigen-presentation or lysosomal genes.
    program({
        'CD79A': 0.90, 'CD79B': 0.80, 'MS4A1': 0.90, 'CD19': 1.10,
        'CD22': 0.65, 'BANK1': 0.65, 'BLK': 0.50, 'PAX5': 0.45,
        'EBF1': 0.45, 'CD72': 0.35, 'FCRLA': 0.35, 'FCRL1': 0.25,
        'CD180': 0.30, 'POU2AF1': 0.35, 'VPREB3': 0.25,
    }, 12.0, {B: 1.20, M: -0.20, P: -0.15, NK: -0.20,
              TM: -0.30, T8: -0.30, T4: -0.30, TR: -0.30})

    program({
        'CD74': 0.70, 'HLA-DRA': 0.50, 'HLA-DRB1': 0.35,
        'HLA-DPA1': 0.25, 'HLA-DPB1': 0.25, 'HLA-DQA1': 0.25,
        'HLA-DQB1': 0.25, 'HLA-DMA': 0.15, 'HLA-DMB': 0.15,
    }, 12.0, {B: 0.45, M: 0.15})

    program({
        'LYZ': 0.75, 'CD14': 1.00, 'S100A8': 0.70, 'S100A9': 0.70,
        'S100A12': 0.60, 'FCN1': 1.00, 'VCAN': 0.65, 'CTSS': 0.30,
        'LST1': 0.60, 'MS4A7': 0.50, 'MNDA': 0.60, 'SERPINA1': 0.50,
        'CSF1R': 0.50, 'AIF1': 0.30, 'CSTA': 0.35, 'MPEG1': 0.40,
        'LGALS3': 0.30, 'CLEC4E': 0.50, 'FGL2': 0.30, 'CFD': 0.20,
        'TYMP': 0.30,
    }, 15.0, {M: 1.10, B: -0.20, P: -0.15, NK: -0.25,
              TM: -0.35, T8: -0.35, T4: -0.35, TR: -0.35})

    # NK cells also express the Fc-receptor/innate-adaptor program.
    program({
        'TYROBP': 0.65, 'FCER1G': 0.60, 'FCGR3A': 0.40,
        'CST3': 0.30, 'CTSD': 0.20, 'LILRB1': 0.30, 'LILRB2': 0.30,
        'CYBB': 0.25, 'LILRA1': 0.20, 'FCGR2A': 0.40,
    }, 9.0, {M: 0.45, NK: 0.35, B: -0.15, P: -0.10,
             TM: -0.20, T8: -0.20, T4: -0.20, TR: -0.20})

    # CD34 enrichment includes both primitive and lineage-primed progenitors.
    program({
        'CD34': 1.50, 'SPINK2': 1.00, 'GATA2': 1.00, 'KIT': 1.00,
        'HLF': 1.30, 'AVP': 1.00, 'CRHBP': 1.10, 'PROM1': 1.00,
        'MEIS1': 0.80, 'HOXA9': 0.90, 'MECOM': 0.80, 'MLLT3': 0.70,
        'PRSS57': 0.80, 'CYTL1': 0.65, 'BAALC': 0.90, 'MYCT1': 0.60,
        'SOCS2': 0.50, 'PROCR': 0.80, 'MPL': 0.80, 'ANGPT1': 0.80,
    }, 13.0, {P: 1.30, B: -0.25, M: -0.25, NK: -0.25,
              TM: -0.30, T8: -0.30, T4: -0.30, TR: -0.30})

    program({
        'MYB': 0.70, 'SOX4': 0.65, 'DNTT': 0.85, 'GATA1': 0.60,
        'TAL1': 0.50, 'HHEX': 0.35, 'TCF4': 0.20, 'FLT3': 0.70,
        'ERG': 0.40, 'CD164': 0.20, 'GFI1B': 0.70, 'NFE2': 0.45,
        'BEX1': 0.50, 'BEX2': 0.50, 'HEMGN': 0.70, 'KIAA0125': 0.40,
    }, 10.0, {P: 0.70})

    program({
        'MPO': 0.80, 'ELANE': 0.80, 'PRTN3': 0.80, 'AZU1': 0.70,
        'CTSG': 0.65, 'DEFA4': 0.55,
    }, 8.0, {P: 0.65, M: 0.10})

    # Globins alone are weak evidence because they can be ambient RNA.
    program({
        'AHSP': 0.70, 'ALAS2': 0.65, 'KLF1': 0.80, 'GYPA': 0.80,
        'HBA1': 0.12, 'HBA2': 0.12, 'HBB': 0.12, 'CA1': 0.20,
    }, 6.0, {P: 0.65})

    program({
        'NKG7': 0.80, 'GNLY': 1.00, 'PRF1': 0.60, 'GZMB': 0.65,
        'GZMH': 0.65, 'KLRD1': 1.00, 'KLRF1': 0.80, 'KLRC1': 0.65,
        'KLRC2': 0.65, 'KLRC3': 0.50, 'NCR1': 1.00, 'NCR3': 0.80,
        'NCAM1': 1.00, 'FGFBP2': 0.60, 'SH2D1B': 0.80, 'S1PR5': 0.60,
        'XCL1': 0.30, 'XCL2': 0.30,
    }, 15.0, {NK: 1.10, T8: 0.12, TM: -0.12, T4: -0.12, TR: -0.12,
              B: -0.15, M: -0.10, P: -0.15})

    # CD45RA-selected CD8 cells can include cytotoxic/effector cells. This
    # program supports both NK and CD8, while CD3 and CD8B separate them.
    program({
        'CTSW': 0.35, 'CCL5': 0.35, 'GZMA': 0.35, 'GZMK': 0.20,
        'CST7': 0.35, 'HOPX': 0.20, 'IL2RB': 0.35, 'ZEB2': 0.20,
        'TBX21': 0.25,
    }, 6.0, {NK: 0.45, T8: 0.25, TM: 0.08})

    program({
        'CD3D': 1.00, 'CD3E': 1.00, 'CD3G': 0.65, 'TRAT1': 0.65,
        'BCL11B': 0.45, 'CD5': 0.40, 'CD6': 0.30, 'LCK': 0.15,
        'LAT': 0.10,
    }, 10.0, {TM: 0.75, T8: 0.75, T4: 0.75, TR: 0.75,
              B: -0.25, M: -0.25, P: -0.40, NK: -0.70})

    # Resting/naive versus antigen-experienced T-cell programs. No CD45
    # isoform is inferred from total PTPRC expression in a 3-prime assay.
    program({
        'CCR7': 0.80, 'LEF1': 0.65, 'TCF7': 0.55, 'SELL': 0.45,
        'NOSIP': 0.30, 'PIK3IP1': 0.35, 'BACH2': 0.25, 'TXNIP': 0.12,
        'SESN3': 0.35, 'LRRN3': 0.50, 'SATB1': 0.25, 'KLF2': 0.20,
        'S1PR1': 0.15,
    }, 9.0, {T4: 0.65, T8: 0.50, TM: -0.30, TR: -0.10})

    program({
        'S100A4': 0.75, 'S100A6': 0.25, 'S100A10': 0.20,
        'S100A11': 0.20, 'ANXA1': 0.45, 'LGALS1': 0.25,
        'VIM': 0.15, 'COTL1': 0.15,
    }, 10.0, {TM: 0.70, TR: 0.30, T4: -0.40, T8: -0.12})

    # Caps of roughly 3 log units keep these decisions sensitive to detection
    # across several genes without letting one highly expressed gene dominate.
    marker('CD8A', 3.0, {T8: 1.25, T4: -0.60, TM: -0.55, TR: -0.60, NK: 0.10})
    marker('CD8B', 3.0, {T8: 2.00, T4: -0.75, TM: -0.70, TR: -0.75, NK: -0.25})
    marker('CD4', 2.5, {T4: 0.45, TM: 0.45, TR: 0.40, T8: -0.35, NK: -0.10})
    marker('MAL', 3.0, {T4: 0.90, T8: 0.22, TM: -0.15, TR: 0.12})
    marker('IL7R', 3.5, {TM: 0.80, T4: 0.30, T8: 0.05, TR: -0.40})
    marker('LTB', 4.0, {T4: 0.30, TM: 0.12, TR: 0.20, T8: 0.03, NK: -0.10})
    marker('AQP3', 3.0, {T4: 0.15, TM: 0.40, T8: -0.08, TR: -0.05})
    marker('NELL2', 3.0, {T4: 0.20, T8: 0.35, TM: -0.10, TR: -0.12})
    marker('IL32', 4.5, {TM: 0.25, TR: 0.50, T8: 0.10, T4: 0.03})
    marker('GIMAP4', 3.0, {TM: 0.15, TR: 0.12, T8: 0.05, T4: -0.08})
    marker('ITM2A', 3.0, {TM: 0.10, TR: 0.25, T4: 0.03})
    marker('GPR183', 2.5, {TM: 0.45, T4: 0.08, T8: -0.05, B: 0.10})
    marker('CD40LG', 3.0, {TM: 0.50, T4: 0.15, TR: -0.20, T8: -0.05})
    marker('KLRB1', 3.0, {TM: 0.60, T4: -0.12, TR: 0.08, T8: -0.05, NK: 0.15})
    marker('RORA', 2.5, {TM: 0.45, T4: -0.08, T8: -0.02, TR: 0.04})
    marker('CCR6', 2.5, {TM: 0.40, T4: -0.08, TR: 0.08})
    marker('CXCR3', 2.5, {TM: 0.30, T8: 0.15, T4: -0.05, TR: 0.05})

    # Independent regulatory markers can rescue each other under dropout.
    # IL7R-low and IL32-high are supporting evidence, not hard requirements:
    # resting Tregs can still express naive-program genes.
    marker('FOXP3', 3.0, {TR: 2.50, TM: -0.30, T4: -0.40, T8: -0.40})
    marker('IL2RA', 3.0, {TR: 1.90, TM: -0.30, T4: -0.40, T8: -0.35})
    marker('CTLA4', 3.0, {TR: 1.65, TM: -0.20, T4: -0.30, T8: -0.30})
    marker('IKZF2', 3.0, {TR: 1.20, TM: -0.12, T4: -0.12, T8: -0.10})
    marker('TNFRSF18', 3.0, {TR: 1.50, TM: -0.15, T4: -0.20, T8: -0.20})
    marker('RTKN2', 3.0, {TR: 1.00, TM: -0.10, T4: -0.10, T8: -0.10})
    marker('TIGIT', 3.0, {TR: 0.90, TM: 0.05, T8: 0.05, T4: -0.15})
    marker('TNFRSF4', 3.0, {TR: 1.20, TM: 0.10, T4: -0.15, T8: -0.15})

    program({
        'CCR8': 1.50, 'LRRC32': 1.30, 'IKZF4': 0.75,
        'IL1R2': 0.80, 'ENTPD1': 0.80, 'FCRL3': 0.70,
    }, 7.0, {TR: 1.00, T4: -0.10, T8: -0.05})

    # Activation markers are less specific than FOXP3/IL2RA. Pooling and
    # limiting them prevents their sheer number from overruling lineage.
    program({
        'TNFRSF1B': 0.90, 'DUSP4': 1.00, 'CCR4': 0.80,
        'ICOS': 0.90, 'BATF': 0.60, 'MAF': 0.50, 'PIM2': 0.50,
        'IL2RG': 0.35, 'RGS1': 0.25,
    }, 6.0, {TR: 0.70, TM: 0.25, T4: -0.10, T8: -0.05})

    if not 1 <= len(hidden_rows) <= 64:
        raise ValueError('Hidden-layer size is outside the allowed range')
    return {
        'W0': w0,
        'b': bias,
        'W1': np.stack(hidden_rows),
        'b1': np.asarray(hidden_bias, dtype=np.float32),
        'W2': np.stack(output_columns, axis=1),
    }
