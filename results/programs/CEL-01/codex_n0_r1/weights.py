"""Fixed PBMC marker classifier. All coefficients are specified by hand.

The hidden units implement upper bounds on individual marker contributions,
a bounded naive/memory contrast, and an IL7R expression threshold. There is
no training, data access, randomness, or parameter estimation in build().
"""

import numpy as np


def build(features, classes):
    expected = (
        'B_cell', 'CD14_monocyte', 'NK_cell', 'CD4_memory_T',
        'CD8_naive_T', 'CD4_naive_T', 'Treg',
    )
    if len(classes) != 7 or set(classes) != set(expected):
        raise ValueError('Expected the seven immune-cell classes from TASK.md')

    gi = {name: i for i, name in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    n = len(features)
    direct = np.zeros((7, n), dtype=np.float64)
    bias = np.zeros(7, dtype=np.float64)

    def output_vector(coefficients):
        out = np.zeros(7, dtype=np.float64)
        for name, value in coefficients.items():
            out[ci[name]] = value
        return out

    def gene_vector(markers):
        out = np.zeros(n, dtype=np.float64)
        for name, value in markers.items():
            if name in gi:
                out[gi[name]] += value
        return out

    def add_module(markers, coefficients):
        direct[:] += np.outer(output_vector(coefficients), gene_vector(markers))

    # Redundant lineage markers tolerate the dropout of any one transcript.
    # Immunoglobulins and antigen-presentation genes have deliberately small
    # weights because they can be ambient or shared with other lineages.
    b_markers = {
        'MS4A1': 0.85, 'CD79A': 1.00, 'CD79B': 0.70,
        'CD19': 0.50, 'CD22': 0.40, 'BANK1': 0.40,
        'BLK': 0.30, 'PAX5': 0.25, 'FCRLA': 0.30, 'FCRL1': 0.25,
        'TCL1A': 0.20, 'IGHD': 0.15, 'IGHM': 0.12, 'IGKC': 0.10,
        'CD74': 0.15, 'HLA-DRA': 0.05, 'CD37': 0.10,
    }
    monocyte_markers = {
        'LYZ': 0.75, 'S100A8': 0.55, 'S100A9': 0.55, 'S100A12': 0.30,
        'FCN1': 0.65, 'CD14': 0.65, 'VCAN': 0.40, 'LST1': 0.35,
        'CTSS': 0.25, 'CST3': 0.22, 'LGALS3': 0.22, 'MS4A7': 0.22,
        'TYROBP': 0.20, 'FCER1G': 0.20, 'AIF1': 0.18,
        'SERPINA1': 0.18, 'CSF1R': 0.25, 'LILRB1': 0.12, 'FGL2': 0.15,
    }
    nk_markers = {
        'NKG7': 0.85, 'GNLY': 0.80, 'KLRD1': 0.65, 'KLRF1': 0.50,
        'FCGR3A': 0.35, 'PRF1': 0.35, 'GZMB': 0.25, 'GZMH': 0.25,
        'FGFBP2': 0.25, 'CTSW': 0.18, 'XCL1': 0.20, 'XCL2': 0.20,
        'KLRC1': 0.25, 'KLRC2': 0.15, 'NCAM1': 0.15,
        'S1PR5': 0.18, 'IL2RB': 0.18, 'CCL5': 0.10, 'GZMM': 0.15,
    }
    t_markers = {
        'CD3D': 0.65, 'CD3E': 0.65, 'CD3G': 0.40, 'TRAC': 0.60,
        'TRBC1': 0.20, 'TRBC2': 0.20, 'TRAT1': 0.20,
        'CD2': 0.12, 'LCK': 0.12, 'CD247': 0.08,
        'BCL11B': 0.15, 'LAT': 0.10, 'CD7': 0.08,
    }
    t_classes = ('CD4_memory_T', 'CD8_naive_T', 'CD4_naive_T', 'Treg')
    add_module(b_markers, {
        'B_cell': 1.00, 'CD14_monocyte': -0.30, 'NK_cell': -0.30,
        **{name: -0.40 for name in t_classes},
    })
    add_module(monocyte_markers, {
        'B_cell': -0.25, 'CD14_monocyte': 1.00, 'NK_cell': -0.40,
        **{name: -0.35 for name in t_classes},
    })
    add_module(nk_markers, {
        'B_cell': -0.15, 'CD14_monocyte': -0.10, 'NK_cell': 1.00,
        **{name: -0.20 for name in t_classes},
    })
    add_module(t_markers, {
        'B_cell': -0.45, 'CD14_monocyte': -0.45, 'NK_cell': -0.85,
        **{name: 1.00 for name in t_classes},
    })

    # CD8B is more specific to T cells than CD8A. NK identity remains governed
    # by its separate lineage score, including negative CD3/TCR evidence.
    cd4_classes = ('CD4_memory_T', 'CD4_naive_T', 'Treg')
    add_module({
        'CD4': 0.35, 'AQP3': 0.10, 'IL7R': 0.10,
        'CD8A': -0.65, 'CD8B': -0.95,
    }, {name: 1.00 for name in cd4_classes})
    add_module({
        'CD8A': 1.30, 'CD8B': 1.65,
        'CD4': -0.30, 'AQP3': -0.15, 'IL7R': -0.10,
        'NELL2': 0.20, 'LINC02446': 0.45, 'CTSW': 0.10, 'CCL5': 0.08,
    }, {'CD8_naive_T': 1.00})

    # Treg identity can accompany either naive or memory transcription.
    # CD127 absence alone is not positive evidence: positive regulatory
    # evidence must overcome the intercept and competing T-cell scores.
    add_module({
        'FOXP3': 2.20, 'IL2RA': 1.45, 'CTLA4': 1.15, 'RTKN2': 1.05,
        'IKZF2': 0.55, 'TIGIT': 0.45, 'TNFRSF18': 0.40,
        'TNFRSF4': 0.35, 'CCR8': 0.30, 'LRRC32': 0.25,
        'LAIR2': 0.25, 'IKZF4': 0.20, 'FCRL3': 0.18,
        'ENTPD1': 0.18, 'ICOS': 0.18, 'CCR4': 0.12,
        'DUSP4': 0.12, 'IL32': 0.10, 'CD40LG': -0.25,
    }, {'Treg': 1.00})

    for name, value in {
        'B_cell': 0.00, 'CD14_monocyte': -0.10, 'NK_cell': -0.20,
        'CD4_memory_T': 0.10, 'CD8_naive_T': -0.80,
        'CD4_naive_T': 0.20, 'Treg': -1.80,
    }.items():
        bias[ci[name]] = value

    hidden_inputs = []
    hidden_biases = []
    hidden_outputs = []

    def hidden(input_weights, intercept, output_weights):
        hidden_inputs.append(input_weights.copy())
        hidden_biases.append(float(intercept))
        hidden_outputs.append(output_weights.copy())

    # For nonnegative log-normalized RNA, x - relu(x - cap) = min(x, cap).
    # This limits dominance by highly expressed or ambient single markers.
    # Caps apply to the direct modules only; the state contrast below has its
    # own bound. Values are hand-chosen on the supplied ln(1 + CP10K) scale.
    caps = {
        'MS4A1': 3.5, 'CD79A': 3.5, 'CD79B': 3.5,
        'CD74': 3.0, 'IGKC': 3.0, 'IGHM': 3.0, 'TCL1A': 3.0,
        'LYZ': 4.0, 'S100A8': 3.5, 'S100A9': 3.5, 'S100A12': 3.0,
        'FCN1': 3.5, 'CD14': 3.0, 'LST1': 3.0, 'CTSS': 3.0,
        'CST3': 3.0, 'TYROBP': 3.0, 'FCER1G': 3.0,
        'NKG7': 4.0, 'GNLY': 4.0, 'KLRD1': 3.0, 'KLRF1': 3.0,
        'FCGR3A': 3.0, 'PRF1': 3.0, 'GZMB': 3.0, 'GZMH': 3.0,
        'FGFBP2': 3.0, 'CCL5': 3.0,
        'CD3D': 3.0, 'CD3E': 3.0, 'CD3G': 3.0, 'TRAC': 3.0,
        'TRBC1': 3.0, 'TRBC2': 3.0,
        'CD4': 2.8, 'CD8A': 3.0, 'CD8B': 3.0,
        'AQP3': 3.0, 'IL7R': 3.5, 'NELL2': 2.8, 'LINC02446': 2.8,
        'FOXP3': 2.5, 'IL2RA': 2.5, 'CTLA4': 2.5, 'RTKN2': 2.5,
        'IKZF2': 2.8, 'TIGIT': 2.8, 'TNFRSF4': 2.8,
        'TNFRSF18': 2.8, 'ICOS': 2.8, 'IL32': 3.5,
    }
    for name, cap in caps.items():
        if name in gi:
            column = gi[name]
            if np.any(direct[:, column]):
                unit = np.zeros(n, dtype=np.float64)
                unit[column] = 1.0
                hidden(unit, -cap, -direct[:, column])

    w0 = direct.copy()

    # Total PTPRC cannot identify CD45RA versus CD45RO in gene-level 3' RNA.
    # Use a redundant differentiation program instead. Generic S100-family
    # signals carry less weight than LEF1/MAL/TCF7 and state-specific markers.
    memory_minus_naive = gene_vector({
        'S100A4': 0.65, 'ANXA1': 0.35, 'S100A6': 0.18,
        'S100A10': 0.15, 'S100A11': 0.12,
        'GZMK': 0.35, 'KLRB1': 0.35, 'CCR6': 0.20, 'IL4R': 0.20,
        'AQP3': 0.15, 'CD44': 0.12, 'IL32': 0.12,
        'ITGB1': 0.15, 'IL7R': 0.15,
        'LEF1': -0.70, 'MAL': -0.65, 'TCF7': -0.55, 'CCR7': -0.45,
        'SELL': -0.22, 'NOSIP': -0.20, 'LDHB': -0.12,
        'PIK3IP1': -0.18, 'BACH2': -0.15, 'SATB1': -0.10, 'TXK': -0.10,
    })
    state_intercept = -0.55
    state_bound = 4.0
    state_outputs = output_vector({'CD4_memory_T': 0.50, 'CD4_naive_T': -0.50})
    w0 += np.outer(state_outputs, memory_minus_naive)
    bias += state_outputs * state_intercept
    hidden(memory_minus_naive, state_intercept - state_bound, -state_outputs)

    # CD4 scores receive +/- 0.5 * clip(state, -4, 4). CD8 receives only
    # 0.5 * clip(-state, 0, 4): a naive bonus without a memory penalty.
    # CD45RA+ CD8 cells can include cytotoxic effector/TEMRA phenotypes.
    cd8_state = output_vector({'CD8_naive_T': 0.50})
    hidden(-memory_minus_naive, -state_intercept - state_bound,
           state_outputs - cd8_state)
    hidden(-memory_minus_naive, -state_intercept, cd8_state)

    # High IL7R contradicts the CD127-low Treg phenotype. A small expression
    # allowance avoids treating every isolated IL7R transcript as decisive.
    if 'IL7R' in gi:
        hidden(gene_vector({'IL7R': 1.0}), -0.75,
               output_vector({'Treg': -0.65}))

    if not 1 <= len(hidden_inputs) <= 64:
        raise ValueError('Hidden-layer width is outside the permitted range')
    return {
        'W0': w0.astype(np.float32),
        'b': bias.astype(np.float32),
        'W1': np.stack(hidden_inputs).astype(np.float32),
        'b1': np.asarray(hidden_biases, dtype=np.float32),
        'W2': np.stack(hidden_outputs, axis=1).astype(np.float32),
    }
