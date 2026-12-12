"""Hand-written, bounded marker programs for the 16 requested PBMC types.

All numbers below are biological heuristics. No data, fitted parameters,
randomness, file access, or external libraries beyond numpy are used by build.
Each program is clip(sum(gene_weight * log_expression) - onset, 0, cap).
The sum of these programs is compiled exactly into one residual ReLU layer.
"""

import numpy as np


B_CELLS = ('B_naive', 'B_memory')
MONOCYTES = ('CD14_monocyte', 'CD16_monocyte')
NK_CELLS = ('NK_CD56dim', 'NK_CD56bright')
CD4_CELLS = ('CD4_naive_T', 'CD4_TCM', 'CD4_TEM', 'Treg')
CD8_CELLS = ('CD8_naive_T', 'CD8_TEM')
T_CELLS = CD4_CELLS + CD8_CELLS + ('MAIT', 'gamma_delta_T')
CLASS_ORDER = B_CELLS + MONOCYTES + NK_CELLS + ('cDC2', 'pDC') + T_CELLS


def _effects(*groups, **individual):
    """Add effects of a shared program to named classes."""
    result = dict(individual)
    for names, coefficient in groups:
        for name in names:
            result[name] = result.get(name, 0.0) + coefficient
    return result


def marker_programs():
    """Return readable, fixed marker rules, also usable for auditing."""
    programs = []

    def add(name, genes, cap, effects, onset=0.0):
        programs.append((name, genes, float(onset), float(cap), effects))

    # Broad identities use several independent transcripts. Immunoglobulin,
    # HLA, and cytotoxic expression alone are deliberately not B/T identities.
    add('B receptor', {'CD79A': .85, 'CD79B': .60, 'CD19': .25}, 3.2,
        _effects((B_CELLS, 1.9), (T_CELLS, -.65), (NK_CELLS, -.65),
                 (MONOCYTES, -.55), cDC2=-.45, pDC=-.45))
    add('B identity', {'MS4A1': .75, 'CD22': .35, 'BANK1': .25,
                       'BLK': .20, 'PAX5': .25, 'CD37': .10}, 2.8,
        _effects((B_CELLS, 1.9), (T_CELLS, -.55), (NK_CELLS, -.55),
                 (MONOCYTES, -.45), cDC2=-.35, pDC=-.35))
    add('CD3 complex', {'CD3D': .75, 'CD3E': .75, 'CD3G': .45}, 3.3,
        _effects((T_CELLS, 1.9), (NK_CELLS, -1.35), (B_CELLS, -.60),
                 (MONOCYTES, -.80), cDC2=-.70, pDC=-.70))
    add('alpha beta T receptor', {'TRAC': .65, 'TRBC1': .35, 'TRBC2': .35,
                                 'TRAT1': .20, 'LCK': .12}, 2.7,
        _effects((T_CELLS, 1.65), (NK_CELLS, -1.05), (B_CELLS, -.45),
                 (MONOCYTES, -.60), cDC2=-.55, pDC=-.55,
                 gamma_delta_T=-.50))
    add('myeloid lysosome', {'LYZ': .60, 'CTSS': .50, 'CTSD': .15,
                            'LILRB2': .20}, 3.0,
        _effects((MONOCYTES, 1.8), (B_CELLS, -.55), (T_CELLS, -.65),
                 (NK_CELLS, -.40), cDC2=.65, pDC=-.25))
    add('monocyte identity', {'LST1': .65, 'AIF1': .50, 'LILRB1': .25,
                             'LILRA1': .20, 'CSF1R': .30}, 2.8,
        _effects((MONOCYTES, 1.8), (B_CELLS, -.50), (T_CELLS, -.65),
                 (NK_CELLS, -.35), cDC2=.40, pDC=-.30))
    add('NK granules', {'NKG7': .65, 'GNLY': .55, 'PRF1': .25,
                        'CST7': .20}, 4.0,
        _effects((NK_CELLS, 1.65), (B_CELLS, -.25),
                 (MONOCYTES, -.15), cDC2=-.25, pDC=-.25))
    add('NK receptors', {'KLRD1': .60, 'KLRF1': .35, 'TYROBP': .25,
                         'FCER1G': .25, 'NCR1': .35}, 2.5,
        _effects((NK_CELLS, 1.65), (B_CELLS, -.25), cDC2=-.20, pDC=-.20))

    # B naive/memory. TCL1A and unswitched immunoglobulin are kept separate:
    # IGHM/IGHD alone do not rule out unswitched/intermediate memory B cells.
    add('TCL1A', {'TCL1A': 1.0}, 2.5,
        dict(B_naive=1.2, B_memory=-.9))
    add('naive B receptors', {'IGHD': .65, 'IGHM': .15,
                              'FCER2': .45, 'IL4R': .20}, 2.5,
        dict(B_naive=.65, B_memory=-.35))
    add('memory B', {'AIM2': .90, 'TNFRSF13B': .80, 'CD27': .60,
                      'FCRL2': .50, 'FCRL5': .50, 'CD82': .25,
                      'GPR183': .12}, 3.5,
        dict(B_naive=-.35, B_memory=.80))
    add('switched B immunoglobulin', {'IGHG1': .50, 'IGHG2': .50,
                                      'IGHG3': .50, 'IGHG4': .50,
                                      'IGHA1': .50, 'IGHA2': .50}, 2.5,
        dict(B_naive=-.40, B_memory=.55))

    # Classical/non-classical monocytes and cDC2. FCGR3A is interpreted with
    # broad lineage evidence, since the same transcript is abundant in NKs.
    add('classical monocyte', {'S100A8': .50, 'S100A9': .55,
                               'S100A12': .55, 'CD14': .75,
                               'FCN1': .40, 'VCAN': .40}, 6.0,
        dict(CD14_monocyte=.60, CD16_monocyte=-.40, cDC2=-.55, pDC=-.30))
    add('nonclassical monocyte', {'FCGR3A': .85, 'MS4A7': .65,
                                  'CDKN1C': .65, 'TCF7L2': .50,
                                  'SIGLEC10': .35, 'IFITM3': .20,
                                  'RHOC': .15}, 5.0,
        dict(CD14_monocyte=-.35, CD16_monocyte=.80, cDC2=-.25))
    add('cDC2 identity', {'FCER1A': 1.0, 'CD1C': .90,
                          'CLEC10A': .90, 'CD1E': .65}, 4.5,
        _effects((MONOCYTES, -.75), (B_CELLS, -.30),
                 (NK_CELLS, -.25), (T_CELLS, -.25), cDC2=2.2, pDC=-.30))
    add('antigen presentation', {'HLA-DRA': .25, 'HLA-DPA1': .20,
                                 'HLA-DPB1': .15, 'CD74': .15}, 3.0,
        dict(cDC2=.35, pDC=.25))

    # pDCs need their own identity, not merely GZMB (also an NK marker) or
    # JCHAIN (also an antibody-secreting-cell marker).
    add('pDC identity', {'LILRA4': 1.0, 'CLEC4C': .95, 'IL3RA': .65,
                         'TCF4': .50, 'PACSIN1': .55, 'SERPINF1': .45,
                         'SMPD3': .35, 'PTCRA': .35}, 5.0,
        _effects((B_CELLS, -.25), (MONOCYTES, -.35),
                 (T_CELLS, -.25), (NK_CELLS, -.30), cDC2=-.35, pDC=2.0))
    add('pDC support', {'JCHAIN': .60, 'GZMB': .30, 'PLD4': .30,
                        'IRF7': .20, 'TSPAN13': .25, 'LAMP5': .30}, 3.0,
        dict(pDC=.90))

    # CD56bright NKs retain cytokine/lymphoid programs and have less of the
    # terminal cytotoxic/FCGR3A program. NCAM1 alone is too sparse to use.
    add('NK bright', {'XCL1': .80, 'XCL2': .80, 'NCAM1': .75,
                       'KLRC1': .55, 'GZMK': .40, 'IL7R': .35,
                       'TCF7': .30, 'KIT': .25, 'SELL': .15}, 4.0,
        dict(NK_CD56dim=-.40, NK_CD56bright=.95))
    add('NK dim', {'FGFBP2': .65, 'FCGR3A': .55, 'GZMB': .30,
                    'GZMH': .35, 'SPON2': .30, 'CX3CR1': .25,
                    'PRF1': .20, 'S1PR5': .20}, 4.5,
        dict(NK_CD56dim=.80, NK_CD56bright=-.90))

    # T-cell co-receptors. The shared coefficients allow MAIT cells to be
    # CD8-positive without automatically making them conventional CD8 TEM.
    add('CD8 co-receptor', {'CD8A': .80, 'CD8B': 1.10}, 3.2,
        _effects((CD4_CELLS, -.75), (CD8_CELLS, 1.25), MAIT=.40))
    add('CD4 co-receptor', {'CD4': 1.0}, 2.0,
        _effects((CD4_CELLS, .65), (CD8_CELLS, -.45),
                 MAIT=-.30, gamma_delta_T=-.25))

    # Naive differentiation is distinguished from lymph-node homing:
    # CCR7/SELL support both naive and central-memory T cells.
    add('naive T differentiation', {'LEF1': .65, 'TCF7': .50,
                                    'MAL': .50, 'BACH2': .15,
                                    'NOSIP': .15, 'PIK3IP1': .10}, 3.5,
        dict(CD4_naive_T=1.0, CD4_TCM=.15, CD4_TEM=-.55,
             Treg=-.25, CD8_naive_T=1.0, CD8_TEM=-.45,
             MAIT=-.55, gamma_delta_T=-.30))
    add('T homing', {'CCR7': .60, 'SELL': .30, 'LTB': .10}, 2.5,
        dict(CD4_naive_T=.45, CD4_TCM=.60, CD4_TEM=-.65,
             Treg=.15, CD8_naive_T=.50, CD8_TEM=-.30,
             MAIT=-.25, gamma_delta_T=-.15))
    add('T memory', {'S100A4': .65, 'AQP3': .50,
                     'ANXA1': .25, 'S100A6': .12}, 3.5,
        dict(CD4_naive_T=-.70, CD4_TCM=.55, CD4_TEM=.70,
             Treg=.10, CD8_naive_T=-.65, CD8_TEM=.30, MAIT=.10))
    add('helper maintenance', {'IL7R': .55, 'LTB': .25,
                               'CD40LG': .30}, 2.7,
        dict(CD4_naive_T=.15, CD4_TCM=.45, CD4_TEM=.35, Treg=.05))
    add('T effector', {'CCL5': .40, 'GZMK': .50, 'GZMA': .20,
                       'NKG7': .20, 'CST7': .20, 'CXCR6': .20,
                       'CCL4': .15, 'PRF1': .15, 'GZMH': .10}, 3.5,
        dict(CD4_naive_T=-.60, CD4_TCM=-.35, CD4_TEM=.65,
             Treg=-.45, CD8_naive_T=-.65, CD8_TEM=.80,
             MAIT=.30, gamma_delta_T=.35))

    # Regulatory identity: multiple partially redundant transcripts make
    # FOXP3 dropout tolerable; TIGIT/ICOS alone cannot identify a Treg.
    add('Treg identity', {'FOXP3': 1.40, 'IL2RA': 1.0, 'CTLA4': .90,
                          'RTKN2': .70, 'IKZF2': .55, 'IKZF4': .45,
                          'TNFRSF18': .30}, 4.8,
        dict(Treg=1.50, CD4_naive_T=-.20, CD4_TCM=-.15,
             CD4_TEM=-.15, CD8_naive_T=-.15, CD8_TEM=-.15), onset=.35)
    add('Treg support', {'TIGIT': .30, 'ICOS': .40, 'CCR4': .30,
                         'DUSP4': .25, 'IL32': .08}, 1.8,
        dict(Treg=.65))

    # MAIT specificity comes primarily from SLC4A10 and the invariant-alpha
    # chain, supplemented by innate-T differentiation and cytokine receptors.
    add('MAIT identity', {'SLC4A10': 1.35, 'TRAV1-2': 1.10,
                          'ZBTB16': .65, 'IL18RAP': .45,
                          'NCR3': .35}, 4.5,
        dict(MAIT=1.65, CD8_TEM=-.20, CD4_TEM=-.15,
             gamma_delta_T=-.15), onset=.40)
    add('MAIT support', {'KLRB1': .45, 'RORA': .30, 'CCR6': .35,
                         'CXCR6': .25, 'IL18R1': .30, 'ABCB1': .20}, 2.6,
        dict(MAIT=.70))

    # TRDC can occur in NK cells. Gamma-chain evidence and CD3 identity
    # therefore have independent contributions, and TRDC is capped tightly.
    add('T delta chain', {'TRDC': 1.0}, 2.5,
        dict(gamma_delta_T=1.10, CD8_TEM=-.20, MAIT=-.15))
    add('T gamma chains', {'TRGC1': 1.0, 'TRGC2': 1.0,
                           'TRDV2': .45, 'TRDV1': .35,
                           'TRGV9': .40, 'TRGV2': .25}, 3.5,
        dict(gamma_delta_T=1.65, CD8_TEM=-.35, CD8_naive_T=-.25,
             CD4_TEM=-.25, CD4_TCM=-.20, CD4_naive_T=-.20,
             MAIT=-.35, NK_CD56dim=-.15, NK_CD56bright=-.15))

    # Missing-CD3 penalty is an exact hinge, expressed as a clipped program
    # with negative gene coefficients. For nonnegative input its upper cap
    # cannot bind. It protects innate-T calls supported by NK-shared markers.
    add('missing CD3', {'CD3D': -1.0, 'CD3E': -1.0, 'CD3G': -.70}, 1.8,
        _effects((T_CELLS, -.35), MAIT=-.55, gamma_delta_T=-.85), onset=-1.8)

    return programs


BIAS = {
    'B_naive': 0.0, 'B_memory': .60,
    'CD14_monocyte': .20, 'CD16_monocyte': -.50,
    'NK_CD56dim': .25, 'NK_CD56bright': -.20,
    'cDC2': -1.0, 'pDC': -.50,
    'CD4_naive_T': 0.0, 'CD4_TCM': -1.50, 'CD4_TEM': -.70,
    'Treg': -1.40, 'CD8_naive_T': -.80, 'CD8_TEM': -.40,
    'MAIT': -1.80, 'gamma_delta_T': -1.30,
}


def build(features, classes):
    """Compile the manually specified scores to the requested numpy arrays."""
    if len(classes) != 16 or set(classes) != set(CLASS_ORDER):
        raise ValueError('Expected the 16 populations specified in TASK.md')
    index = {gene: i for i, gene in enumerate(features)}
    class_index = {name: i for i, name in enumerate(classes)}
    n_features = len(features)
    w0 = np.zeros((len(classes), n_features), dtype=np.float32)
    bias = np.array([BIAS[name] for name in classes], dtype=np.float32)
    hidden_rows, hidden_bias, hidden_outputs = [], [], []

    def hinge(row, offset, outputs):
        hidden_rows.append(row.copy())
        hidden_bias.append(offset)
        hidden_outputs.append(outputs.copy())

    for _, genes, onset, cap, effects in marker_programs():
        row = np.zeros(n_features, dtype=np.float32)
        for gene, coefficient in genes.items():
            if gene in index:
                row[index[gene]] += coefficient
        outputs = np.zeros(len(classes), dtype=np.float32)
        for name, coefficient in effects.items():
            outputs[class_index[name]] = coefficient
        if onset == 0.0 and all(value >= 0.0 for value in genes.values()):
            # Input log-normalized expression is nonnegative, so the first
            # ReLU is exactly linear and can be put in the residual branch.
            w0 += outputs[:, None] * row[None, :]
        else:
            hinge(row, -onset, outputs)
        hinge(row, -onset - cap, -outputs)

    if not 1 <= len(hidden_rows) <= 64:
        raise ValueError('Hidden layer must have between 1 and 64 units')
    return {
        'W0': w0,
        'b': bias,
        'W1': np.stack(hidden_rows),
        'b1': np.array(hidden_bias, dtype=np.float32),
        'W2': np.stack(hidden_outputs, axis=1),
    }
