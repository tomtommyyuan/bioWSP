"""Hand-specified PBMC classifier; no fitting, data access, or randomness.

The hidden units implement capped marker programs and a piecewise-linear
naive/memory decision. All constants below are biological design choices.
"""

import numpy as np


def build(features, classes):
    """Return weights in the caller's feature and class order."""
    gene_index = {name: i for i, name in enumerate(features)}
    class_index = {name: i for i, name in enumerate(classes)}
    expected = {
        'B_cell', 'CD14_monocyte', 'NK_cell', 'CD4_memory_T',
        'CD8_naive_T', 'CD4_naive_T', 'Treg',
    }
    if set(classes) != expected or len(classes) != 7:
        raise ValueError('Expected the seven specified immune-cell classes')

    W0 = np.zeros((len(classes), len(features)), dtype=np.float32)
    b = np.zeros(len(classes), dtype=np.float32)
    hidden_rows, hidden_biases, hidden_outputs = [], [], []
    t_cells = ('CD4_memory_T', 'CD8_naive_T', 'CD4_naive_T', 'Treg')
    cd4_cells = ('CD4_memory_T', 'CD4_naive_T', 'Treg')

    def row(genes):
        result = np.zeros(len(features), dtype=np.float32)
        for gene, value in genes.items():
            # Suffixed symbols are distinct input features. Do not count them
            # again merely because their unsuffixed symbol is a marker.
            index = gene_index.get(gene)
            if index is not None:
                result[index] += value
        return result

    def outputs(values):
        result = np.zeros(len(classes), dtype=np.float32)
        for name, value in values.items():
            result[class_index[name]] = value
        return result

    def hidden(gene_row, bias, output_row):
        hidden_rows.append(gene_row.copy())
        hidden_biases.append(bias)
        hidden_outputs.append(output_row.copy())

    def program(genes, ceiling, values):
        """Add values * min(sum(gene_weight * x), ceiling).

        Inputs and the program's gene weights are nonnegative, so one ReLU
        and the direct path suffice: min(s, c) = s - relu(s - c).
        """
        gene_row = row(genes)
        output_row = outputs(values)
        W0[:] += output_row[:, None] * gene_row[None, :]
        hidden(gene_row, -ceiling, -output_row)

    def marker(gene, ceiling, values):
        program({gene: 1.0}, ceiling, values)

    # Broad lineage programs. Several independent markers can compensate for
    # transcript dropout. Shared APC or innate genes are only auxiliary cues.
    for name in ('B_cell', 'CD14_monocyte', 'NK_cell'):
        b[class_index[name]] = -0.75

    b_core_out = {
        'B_cell': 1.0, 'CD14_monocyte': -0.12, 'NK_cell': -0.20,
        **{name: -0.35 for name in t_cells},
    }
    program({
        'CD79A': 0.85, 'MS4A1': 0.75, 'CD79B': 0.65, 'CD19': 0.70,
        'CD22': 0.40, 'BANK1': 0.30, 'BLK': 0.30, 'FCRLA': 0.30,
        'VPREB3': 0.30, 'PAX5': 0.25,
    }, 9.0, b_core_out)
    program({
        'CD74': 0.18, 'HLA-DRA': 0.12, 'HLA-DPA1': 0.08,
        'IGHM': 0.20, 'IGHD': 0.20, 'TCL1A': 0.18,
    }, 2.0, {'B_cell': 1.0})

    program({
        'LYZ': 0.50, 'CD14': 0.70, 'FCN1': 0.65, 'VCAN': 0.45,
        'S100A8': 0.45, 'S100A9': 0.35, 'S100A12': 0.30,
        'MNDA': 0.35, 'CTSS': 0.25, 'LST1': 0.30,
        'AIF1': 0.20, 'SERPINA1': 0.20,
    }, 10.0, {
        'CD14_monocyte': 1.0, 'B_cell': -0.15, 'NK_cell': -0.30,
        **{name: -0.40 for name in t_cells},
    })
    program({
        'LILRB1': 0.25, 'LILRB2': 0.35, 'MS4A7': 0.30,
        'SLC11A1': 0.30, 'CLEC7A': 0.25, 'CTSD': 0.12,
    }, 1.5, {'CD14_monocyte': 1.0})

    program({
        'NKG7': 0.70, 'GNLY': 0.55, 'KLRD1': 0.80, 'KLRF1': 0.65,
        'PRF1': 0.40, 'GZMB': 0.35, 'GZMH': 0.25, 'CTSW': 0.25,
        'XCL1': 0.40, 'XCL2': 0.40, 'NCAM1': 0.55, 'NCR1': 0.45,
    }, 9.5, {
        'NK_cell': 1.0, 'B_cell': -0.10,
        **{name: -0.15 for name in t_cells},
    })
    program({
        'TYROBP': 0.25, 'FCER1G': 0.25, 'FCGR3A': 0.20,
    }, 1.75, {'NK_cell': 1.0, 'CD14_monocyte': 0.25})

    program({
        'CD3D': 0.55, 'CD3E': 0.55, 'CD3G': 0.45, 'TRAC': 0.50,
        'TRBC1': 0.25, 'TRBC2': 0.25, 'TRAT1': 0.30, 'BCL11B': 0.20,
    }, 8.0, {
        **{name: 1.0 for name in t_cells},
        'B_cell': -0.40, 'CD14_monocyte': -0.40, 'NK_cell': -0.95,
    })

    # The naive/memory axis uses multiple genes rather than total PTPRC,
    # whose gene-level counts cannot distinguish CD45RA and CD45RO isoforms.
    state_row = row({
        'CCR7': 0.55, 'LEF1': 0.55, 'TCF7': 0.45, 'MAL': 0.40,
        'NOSIP': 0.18, 'SELL': 0.18, 'PIK3IP1': 0.14,
        'LRRN3': 0.10, 'BACH2': 0.10, 'SATB1': 0.10, 'NELL2': 0.08,
        'S100A4': -0.50, 'ANXA1': -0.25, 'S100A6': -0.12,
        'S100A11': -0.12, 'IL32': -0.18, 'GZMK': -0.25,
        'GZMA': -0.20, 'CCL5': -0.18, 'KLRB1': -0.10,
        'LGALS1': -0.08, 'S100A10': -0.07, 'VIM': -0.07,
        'CD44': -0.08,
    })
    state_bias, state_limit = -0.15, 2.0
    # z = clip(state_row @ x + state_bias, -2, 2).
    # CD4 naive gets z, CD4 memory gets -z. CD8 and Treg receive |z|,
    # letting their identity evidence compete against either CD4 state.
    b[class_index['CD4_naive_T']] -= state_limit
    for name in ('CD4_memory_T', 'CD8_naive_T', 'Treg'):
        b[class_index[name]] += state_limit
    hidden(state_row, state_bias + state_limit, outputs({
        'CD4_naive_T': 1.0, 'CD4_memory_T': -1.0,
        'CD8_naive_T': -1.0, 'Treg': -1.0,
    }))
    hidden(state_row, state_bias, outputs({
        'CD8_naive_T': 2.0, 'Treg': 2.0,
    }))
    hidden(state_row, state_bias - state_limit, outputs({
        'CD4_naive_T': -1.0, 'CD4_memory_T': 1.0,
        'CD8_naive_T': -1.0, 'Treg': -1.0,
    }))

    # CD8B is more specific than CD8A. CD4 RNA is sparse and is therefore
    # supporting evidence rather than a prerequisite for any CD4 class.
    b[class_index['CD8_naive_T']] -= 1.65
    marker('CD8A', 2.6, {
        'CD8_naive_T': 0.90, **{name: -0.35 for name in cd4_cells},
    })
    marker('CD8B', 2.4, {
        'CD8_naive_T': 1.25, **{name: -0.60 for name in cd4_cells},
    })
    marker('CD4', 2.5, {
        'CD8_naive_T': -0.20, **{name: 0.15 for name in cd4_cells},
    })
    marker('CD40LG', 2.5, {
        'CD8_naive_T': -0.20, 'CD4_naive_T': 0.15,
        'CD4_memory_T': 0.15,
    })

    # Regulatory identity: sparse but specific core markers carry most of
    # the evidence. Cap each one to reduce dependence on transcript abundance.
    # IL7R opposes the CD25-high / CD127-low protein definition; its absence
    # alone is never enough to overcome the negative regulatory intercept.
    b[class_index['Treg']] -= 2.35
    for gene, weight, ceiling in (
        ('FOXP3', 1.70, 2.2),
        ('IL2RA', 1.25, 2.6),
        ('CTLA4', 0.90, 2.2),
        ('RTKN2', 0.85, 2.0),
        ('IKZF2', 0.65, 2.2),
        ('TIGIT', 0.45, 2.2),
    ):
        marker(gene, ceiling, {'Treg': weight})
    program({
        'TNFRSF4': 0.35, 'TNFRSF18': 0.35, 'LRRC32': 0.25,
        'CCR8': 0.30, 'LAIR2': 0.30, 'FCRL3': 0.20,
        'ICOS': 0.15, 'CCR4': 0.12, 'ENTPD1': 0.12,
    }, 1.25, {'Treg': 1.0})
    marker('IL7R', 3.0, {'Treg': -0.55})

    return {
        'W0': W0,
        'b': b,
        'W1': np.stack(hidden_rows).astype(np.float32),
        'b1': np.asarray(hidden_biases, dtype=np.float32),
        'W2': np.stack(hidden_outputs, axis=1).astype(np.float32),
    }
