import numpy as np


def build(features, classes):
    """Handwritten, bounded marker scores; no data, fitting, or external state.

    Each signal is min(sum_g a[g] * x[g] / 3, cap).  The input is
    nonnegative log-normalized expression.  One positive linear term and
    one negative ReLU implement each cap exactly.  A few transcripts of
    the same marker consequently cannot outweigh an entire other lineage.
    All constants below are biological judgments, not estimated parameters.
    """
    expected = (
        'B_cell', 'CD14_monocyte', 'CD34_progenitor', 'NK_cell',
        'CD4_memory_T', 'CD8_naive_T', 'CD4_naive_T', 'Treg',
    )
    if len(classes) != 8 or set(classes) != set(expected):
        raise ValueError('Expected the eight immune populations in TASK.md')
    ci = {name: i for i, name in enumerate(classes)}
    gi = {}
    for i, name in enumerate(features):
        # Repeated symbols refer to separate input columns. Pool their
        # evidence within the same bounded biological signal.
        stem, sep, suffix = name.rpartition('_')
        base = stem if sep and suffix.isdigit() else name
        gi.setdefault(base, []).append(i)

    B, M, P, N, TM, T8, T4, R = expected
    tcells = (TM, T8, T4, R)
    W0 = np.zeros((len(classes), len(features)), dtype=np.float32)
    b = np.zeros(len(classes), dtype=np.float32)
    for name, value in {
        B: -1.0, M: -1.0, P: -1.3, N: -1.2,
        TM: 0.10, T8: 0.0, T4: 0.60, R: -0.50,
    }.items():
        b[ci[name]] = value
    hidden, thresholds, output = [], [], []

    def out(values=None, t=0.0):
        result = {name: t for name in tcells}
        if values:
            result.update(values)
        return result

    def signal(genes, cap, effects):
        """Add a bounded positive marker or marker-set score."""
        if isinstance(genes, str):
            genes = {g: 1.0 for g in genes.split()}
        row = np.zeros(len(features), dtype=np.float32)
        for gene, weight in genes.items():
            for j in gi.get(gene, ()):
                row[j] += weight / 3.0
        if not np.any(row):
            return
        effect = np.zeros(len(classes), dtype=np.float32)
        for name, value in effects.items():
            effect[ci[name]] = value
        W0[:] += effect[:, None] * row[None, :]
        hidden.append(row)
        thresholds.append(-cap)
        output.append(-effect)

    # Mature B cells: receptor components carry much more weight than
    # antigen presentation, which is also prominent in monocytes.
    signal({'CD79A': 1.0, 'CD79B': 0.9, 'MS4A1': 1.1, 'CD19': 1.1},
           2.6, out({B: 3.0, M: -0.7, P: -0.8, N: -0.9}, t=-1.15))
    signal({'CD22': 1.0, 'CD72': 0.7, 'BANK1': 0.8, 'BLK': 0.8,
            'PAX5': 0.8, 'EBF1': 0.7, 'FCRL1': 0.8, 'VPREB3': 0.8,
            'LINC00926': 0.7},
           1.8, out({B: 1.7, P: -0.2}, t=-0.4))
    signal({'TCL1A': 0.8, 'IGLL5': 1.0, 'IGJ': 0.6, 'MZB1': 0.7,
            'FCRL2': 0.6},
           1.6, {B: 1.2})
    signal({'CD74': 0.7, 'HLA-DRA': 0.6, 'HLA-DPA1': 0.4,
            'HLA-DPB1': 0.4, 'HLA-DQA1': 0.4, 'HLA-DQB1': 0.4},
           2.0, {B: 0.55, M: 0.35})

    # Monocytes: several independent myeloid programs protect against
    # dropout of CD14. TYROBP/FCER1G are shared with NK cells.
    signal('LYZ', 1.0,
           out({B: -0.6, M: 1.9, P: -0.1, N: -0.45}, t=-0.8))
    signal({'S100A8': 1.0, 'S100A9': 1.0, 'S100A12': 0.8},
           2.0, out({B: -0.4, M: 1.55, N: -0.65}, t=-0.55))
    signal({'CD14': 1.2, 'FCN1': 1.0, 'VCAN': 0.8, 'CLEC4E': 0.5},
           1.8, out({B: -0.6, M: 2.4, P: -0.7, N: -1.2}, t=-0.85))
    signal({'LST1': 0.7, 'AIF1': 0.7, 'CTSS': 0.45, 'MS4A7': 0.8,
            'SERPINA1': 0.7, 'LGALS3': 0.6, 'MNDA': 0.8,
            'CSF1R': 0.8, 'FCGR1A': 0.8, 'LILRB2': 0.6,
            'CST3': 0.35, 'CTSD': 0.25},
           2.4, out({M: 1.3, P: -0.25}, t=-0.5))
    signal({'TYROBP': 1.0, 'FCER1G': 1.0},
           1.8, out({B: -0.35, M: 1.0, N: 1.35}, t=-0.7))

    # NK identity uses innate receptors and adaptor proteins, not just
    # cytotoxicity: CD45RA-selected CD8 cells may also be cytotoxic.
    signal({'KLRD1': 1.1, 'KLRF1': 1.0, 'KLRC1': 0.8, 'KLRC2': 0.8,
            'NCR1': 1.0, 'NCR3': 0.8, 'S1PR5': 0.8, 'NCAM1': 0.9,
            'SH2D1B': 1.0},
           2.4, out({N: 2.1, B: -0.5, P: -0.6,
                     T8: -0.15}, t=-0.35))
    signal('NKG7', 1.0,
           {N: 1.8, B: -0.3, P: -0.3, TM: -0.10, T8: 0.55,
            T4: -0.35, R: -0.25})
    signal('GNLY', 1.0,
           {N: 2.1, B: -0.4, P: -0.5, TM: -0.25, T8: 0.15,
            T4: -0.35, R: -0.35})
    signal({'PRF1': 1.0, 'GZMB': 0.8, 'GZMH': 0.9, 'CTSW': 0.7},
           2.0, {N: 0.9, TM: -0.05, T8: 0.45, T4: -0.25, R: -0.15})
    signal({'CCL5': 1.0, 'GZMA': 0.7, 'GZMM': 0.7, 'XCL1': 0.5,
            'XCL2': 0.5},
           1.5, {N: 0.55, TM: 0.12, T8: 0.5, T4: -0.20, R: -0.05})

    # CD34 selection includes primitive and lineage-primed progenitors.
    # Mature-cell exclusions keep SOX4 and other shared genes supportive.
    signal('CD34', 1.0,
           out({P: 3.8, B: -0.4, M: -0.4, N: -0.4}, t=-0.9))
    signal('SPINK2', 1.0,
           out({P: 3.4, B: -0.35, M: -0.3, N: -0.35}, t=-0.8))
    signal({'GATA2': 1.0, 'KIT': 1.0, 'PROM1': 1.0, 'PRSS57': 1.0,
            'HLF': 0.9, 'MEIS1': 0.7, 'HOXA9': 0.8, 'HOXA10': 0.6,
            'MECOM': 0.8, 'CYTL1': 0.8, 'CRHBP': 0.8,
            'EGFL7': 0.7, 'GUCY1A3': 0.6},
           2.5, out({P: 2.0, M: -0.2}, t=-0.45))
    signal({'MYB': 0.8, 'MLLT3': 0.6, 'TAL1': 0.8, 'GATA1': 0.8,
            'KLF1': 0.7, 'GFI1B': 0.7, 'HES1': 0.4},
           1.8, {P: 1.2})
    signal({'MPO': 1.2, 'ELANE': 1.2, 'PRTN3': 1.1, 'AZU1': 1.0,
            'CTSG': 0.8, 'DEFA4': 0.8},
           2.2, out({P: 2.1, M: 0.15, N: -0.2}, t=-0.6))
    signal({'DNTT': 1.0, 'IGLL1': 0.8, 'VPREB1': 0.8, 'RAG1': 0.7,
            'RAG2': 0.7},
           1.6, {P: 1.6})
    signal('SOX4', 1.0, {P: 0.85, T4: 0.12, T8: 0.15})

    # Shared T-cell evidence. All four T classes receive the same score
    # here, leaving subtype decisions to the markers below.
    signal({'CD3D': 1.0, 'CD3E': 1.0, 'CD3G': 0.8},
           2.5, out({B: -1.0, M: -1.0, P: -1.15, N: -1.75}, t=2.0))
    signal({'CD2': 0.6, 'CD5': 0.8, 'CD6': 0.6, 'TRAT1': 0.9,
            'BCL11B': 0.8, 'SKAP1': 0.4, 'LCK': 0.35},
           1.8, out({P: -0.35, N: -0.45}, t=0.8))

    # CD8B is more specific to T cells than CD8A, which also occurs in NK.
    signal('CD8A', 1.0,
           {T8: 2.65, TM: -0.65, T4: -0.85, R: -0.75})
    signal('CD8B', 1.0,
           {T8: 3.2, TM: -1.1, T4: -1.25, R: -1.1, N: -1.25})
    signal('CD4', 1.0, {TM: 0.75, T4: 0.75, R: 0.75, T8: -1.2})

    # Naive/central-memory programs. No CD45 splice-form inference is
    # possible from a single PTPRC gene-level feature.
    signal({'TCF7': 1.0, 'LEF1': 1.0}, 1.8,
           {T4: 0.85, T8: 0.85, TM: -0.60, R: 0.20})
    signal('CCR7', 1.0, {T4: 0.65, T8: 0.55, TM: -0.15, R: 0.15})
    signal('SELL', 1.0, {T4: 0.35, T8: 0.55, TM: -0.20, R: 0.10})
    signal('MAL', 1.0, {T4: 0.85, T8: 0.30, TM: -0.45})
    signal({'NOSIP': 0.7, 'PIK3IP1': 0.8, 'BACH2': 0.7,
            'TSPAN32': 0.5},
           1.6, {T4: 0.30, T8: 0.30, TM: -0.10, R: 0.05})
    signal('LDHB', 1.0, {T4: 0.5, T8: 0.6, TM: -0.20, R: -0.05})
    signal('NELL2', 1.0, {T8: 0.95, TM: -0.10, R: -0.10})

    # IL7R alone does not distinguish naive and memory helper cells.
    # Its clearest contrast here is conventional helper cells versus Treg.
    signal('IL7R', 1.0, {TM: 0.65, T4: 0.20, T8: -0.20, R: -0.55})
    signal('LTB', 1.0, {TM: 0.15, T4: 0.10, T8: -0.05})
    signal('S100A4', 1.0, {TM: 0.80, T4: -0.30, T8: -0.15, R: 0.20})
    signal({'S100A6': 0.8, 'S100A11': 0.4}, 1.3,
           {TM: 0.32, T4: -0.15, T8: -0.08, R: 0.15})
    signal('ANXA1', 1.0, {TM: 0.65, T4: -0.40, T8: -0.10, R: 0.05})
    signal('AQP3', 1.0, {TM: 0.35, T4: 0.20, T8: -0.20, R: -0.10})
    signal('IL32', 1.0, {TM: 0.35, T4: -0.25, T8: -0.10, R: 0.60})
    signal('GIMAP4', 1.0, {TM: 0.35, T4: -0.10, T8: 0.05, R: 0.05})
    signal('CD40LG', 1.0, {TM: 0.80, T4: 0.35, T8: -0.60, R: -0.15})
    signal({'GATA3': 0.8, 'ZBTB7B': 1.0}, 1.2,
           {TM: 0.40, T4: 0.40, T8: -0.40, R: 0.30})
    signal('C1orf21', 1.0, {T8: 0.45, N: 0.25})
    signal('GZMK', 1.0, {TM: 0.25, T8: 0.35, T4: -0.25, R: -0.10,
                         N: 0.25})

    # Treg: strong individual markers plus weaker, redundant supporting
    # programs, including markers of resting/naive regulatory cells.
    signal('FOXP3', 1.0, {R: 3.8, TM: -0.6, T4: -0.6, T8: -0.6})
    signal('IL2RA', 1.0, {R: 3.2, TM: -0.35, T4: -0.45, T8: -0.35})
    signal('CTLA4', 1.0, {R: 2.6, TM: -0.25, T4: -0.45, T8: -0.35})
    signal('IKZF2', 1.0, {R: 1.35, TM: -0.15, T4: -0.05})
    signal('IKZF4', 1.0, {R: 1.0, TM: -0.10, T4: -0.05})
    signal('RTKN2', 1.0, {R: 1.10})
    signal({'TNFRSF18': 1.0, 'TNFRSF4': 0.8}, 1.5,
           {R: 0.95, TM: 0.05, T4: -0.10, T8: -0.10})
    signal('TIGIT', 1.0, {R: 0.9, TM: 0.10, T8: 0.10, T4: -0.15})
    signal({'CCR4': 1.0, 'CCR8': 0.7}, 1.2, {R: 0.6, TM: 0.20})
    signal({'LRRC32': 1.0, 'ENTPD1': 0.7, 'LAYN': 0.6}, 1.2,
           {R: 0.65})
    signal({'DUSP4': 0.8, 'BATF': 0.7}, 1.2, {R: 0.55, TM: 0.15})
    signal('FCRL3', 1.0, {R: 0.65, B: 0.30})
    signal({'TNFRSF1B': 0.8, 'PIM2': 0.6}, 1.3, {R: 0.4, TM: 0.05})
    signal('LGALS1', 1.0, {R: 0.35, TM: 0.10})
    signal({'CCR6': 0.9, 'CXCR3': 0.6, 'KLRB1': 0.6, 'IL18R1': 0.6},
           1.5, {TM: 0.45, R: 0.15, T4: -0.15, T8: 0.05})

    if not 1 <= len(hidden) <= 64:
        raise ValueError('Hidden-layer budget exceeded')
    return {
        'W0': W0,
        'b': b,
        'W1': np.stack(hidden),
        'b1': np.asarray(thresholds, dtype=np.float32),
        'W2': np.stack(output, axis=1),
    }
