"""Hand-specified PBMC classifier; no observations or fitted parameters.

Each marker program is a capped, nonnegative weighted sum of log-normalized
gene expression.  A cap prevents one abundant transcript from overwhelming
several independent markers.  Eight additional rectifiers encode supporting
co-expression or differentiation-state evidence.  All constants are manual.
"""

import numpy as np


def build(features, classes):
    idx = {gene: j for j, gene in enumerate(features)}
    ci = {name: j for j, name in enumerate(classes)}
    n_features, n_classes = len(features), len(classes)
    W0 = np.zeros((n_classes, n_features), dtype=np.float32)
    b = np.zeros(n_classes, dtype=np.float32)
    hidden_rows, hidden_biases, hidden_outputs = [], [], []
    programs = {}

    def program(name, genes, scale):
        """Define min(sum(gene weights * x) / scale, 1)."""
        if isinstance(genes, str):
            genes = {gene: 1.0 for gene in genes.split()}
        programs[name] = (
            {gene: weight / scale for gene, weight in genes.items()},
            np.zeros(n_classes, dtype=np.float32),
        )

    # B lineage and maturation. IGHM is deliberately not used to separate
    # naive from memory: unswitched memory B cells also express it strongly.
    program('B_core', 'MS4A1 CD79A CD79B CD19', 8.0)
    program('B_support', 'CD22 BANK1 CD19', 5.0)
    program('MHC_II', 'HLA-DRA HLA-DPA1 HLA-DPB1 CD74', 14.0)
    program('TCL1A', 'TCL1A', 2.5)
    program('IGHD', 'IGHD', 2.5)
    program('B_naive_support', 'FCER2 IL4R BTLA', 4.0)
    program('B_memory_core', 'CD27 TNFRSF13B AIM2', 4.0)
    program('B_switched', 'IGHG1 IGHG2 IGHG3 IGHG4 IGHA1 IGHA2', 5.0)
    program('B_memory_support', 'COCH FCRL2 FCRL3 CD80', 4.0)

    # Myeloid identity, classical/non-classical polarization, and DC identity.
    program('myeloid', 'LST1 AIF1 LILRB1', 8.0)
    program('phagocyte', 'CTSS LILRB2 MS4A6A', 8.0)
    program('lysozyme', 'LYZ CST3', 9.0)
    program('classical', 'CD14 FCN1 VCAN', 8.0)
    program('inflammatory', 'S100A8 S100A9 S100A12', 12.0)
    program('FCGR3A', 'FCGR3A', 3.0)
    program('nonclassical', 'MS4A7 LILRA1', 5.0)
    program('nonclassical_specific', 'CDKN1C TCF7L2 LYPD2', 3.0)
    program('cDC2_core', 'FCER1A CD1C', 5.0)
    program('cDC2_support', 'CD1E CLEC10A', 3.0)
    program('pDC_core', 'LILRA4 CLEC4C', 4.0)
    program('pDC_program', 'TCF4 PACSIN1 SERPINF1', 5.0)
    program('pDC_secretory', 'JCHAIN GZMB SCAMP5', 7.0)

    # T-cell identity and differentiation. Shared T-cell programs have exactly
    # the same coefficients in all eight T-cell classes.
    program('T_core', 'CD3D CD3E CD3G', 6.0)
    program('TCR_ab', 'TRAC TRBC1 TRBC2', 6.0)
    program('CD4', 'CD4', 2.0)
    program('CD8A', 'CD8A', 2.5)
    program('CD8B', 'CD8B', 2.0)
    program('naive_T', 'LEF1 TCF7', 4.0)
    program('homing', 'CCR7 SELL', 5.0)
    program('resting_T', 'MAL NOSIP PIK3IP1', 6.0)
    program('IL7R', 'IL7R', 3.0)
    program('memory_T', 'S100A4 ANXA1', 6.0)
    program('helper_memory', 'AQP3 GPR183 CD40LG', 5.0)
    program('GZMK', 'GZMK', 3.0)
    program('effector', 'CCL5 GZMA', 8.0)
    program('cytotoxic', 'PRF1 CTSW GZMB GZMH', 9.0)

    # NK identity is distinct from general cytotoxicity, which is also common
    # in CD8, MAIT and gamma-delta T cells.
    program('NK_core', 'NKG7 GNLY KLRD1', 9.0)
    program('innate_adaptors', 'TYROBP FCER1G', 6.0)
    program('NK_receptors', 'KLRD1 KLRF1 NCR1', 5.0)
    program('NK_dim', 'FGFBP2 SPON2', 6.0)
    program('XCL', 'XCL1 XCL2', 5.0)
    program('KLRC1', 'KLRC1', 2.5)
    program('NCAM1', 'NCAM1', 2.0)

    # Regulatory and unconventional T-cell markers are scored independently
    # so that dropout of one hallmark does not erase all subtype evidence.
    program('FOXP3', 'FOXP3', 1.6)
    program('IL2RA', 'IL2RA', 2.0)
    program('CTLA4', 'CTLA4', 2.0)
    program('IKZF2', 'IKZF2', 2.4)
    program('Treg_support', 'TNFRSF18 TNFRSF4 RTKN2 LRRC32', 4.0)
    program('SLC4A10', 'SLC4A10', 2.0)
    program('KLRB1', 'KLRB1', 2.5)
    program('MAIT_IL18', 'IL18R1 IL18RAP', 4.0)
    program('MAIT_program', 'ZBTB16 RORC CCR6', 4.0)
    program('TRAV1_2', 'TRAV1-2', 1.5)
    program('TRDC', 'TRDC', 2.0)
    program('TRGC', 'TRGC1 TRGC2', 2.5)
    program('TCR_gd_variable', 'TRDV1 TRDV2 TRDV3 TRGV9', 3.0)

    def score(names, **coefficients):
        if isinstance(names, str):
            names = [names]
        for name in names:
            if name in ci:
                for marker, value in coefficients.items():
                    programs[marker][1][ci[name]] += value

    def bias(name, value):
        if name in ci:
            b[ci[name]] += value

    b_cells = ['B_naive', 'B_memory']
    monocytes = ['CD14_monocyte', 'CD16_monocyte']
    nk_cells = ['NK_CD56dim', 'NK_CD56bright']
    t_cells = ['CD4_naive_T', 'CD4_TCM', 'CD4_TEM', 'Treg',
               'CD8_naive_T', 'CD8_TEM', 'MAIT', 'gamma_delta_T']

    score(b_cells, B_core=8.0, B_support=2.0, MHC_II=1.0,
          T_core=-4.0, myeloid=-3.0, NK_core=-2.0)
    score('B_naive', TCL1A=3.0, IGHD=1.4, B_naive_support=0.9,
          B_memory_core=-1.3, B_switched=-0.8)
    score('B_memory', TCL1A=-1.9, IGHD=-0.45, B_memory_core=2.0,
          B_switched=1.4, B_memory_support=0.8)
    bias('B_naive', -0.4)
    bias('B_memory', 0.3)

    score(monocytes, myeloid=5.0, phagocyte=2.0, lysozyme=1.5,
          MHC_II=0.5, T_core=-4.0, B_core=-4.0, NK_receptors=-2.0)
    score('CD14_monocyte', classical=3.0, inflammatory=2.0,
          FCGR3A=-0.8, nonclassical_specific=-0.7)
    score('CD16_monocyte', FCGR3A=2.4, nonclassical=2.0,
          nonclassical_specific=2.4, classical=-1.5, inflammatory=-1.2)
    bias('CD14_monocyte', 0.1)
    bias('CD16_monocyte', -0.6)

    score('cDC2', myeloid=1.0, lysozyme=1.0, MHC_II=2.0,
          cDC2_core=5.0, cDC2_support=4.0, T_core=-4.0, B_core=-3.5,
          NK_core=-2.5, classical=-1.3, inflammatory=-1.0,
          FCGR3A=-1.0, nonclassical_specific=-0.8)
    bias('cDC2', -0.4)
    score('pDC', pDC_core=7.0, pDC_program=4.0, pDC_secretory=2.0,
          MHC_II=1.5, lysozyme=0.5, T_core=-4.0, B_core=-3.0,
          myeloid=-2.0, NK_core=-2.0, classical=-1.0)
    bias('pDC', -0.8)

    score(nk_cells, NK_core=5.5, innate_adaptors=2.0, NK_receptors=1.5,
          cytotoxic=1.0, T_core=-5.0, TCR_ab=-1.0, B_core=-3.0,
          phagocyte=-2.5, classical=-2.0, nonclassical_specific=-1.5)
    score('NK_CD56dim', NK_dim=2.5, FCGR3A=1.8, cytotoxic=1.0, XCL=-1.0)
    score('NK_CD56bright', XCL=3.0, GZMK=2.2, KLRC1=1.2, NCAM1=1.2,
          IL7R=0.5, NK_dim=-2.5, FCGR3A=-1.0, cytotoxic=-0.5)
    bias('NK_CD56bright', -0.8)

    score(t_cells, T_core=7.0, TCR_ab=2.5, B_core=-3.5,
          myeloid=-2.5, phagocyte=-1.5)
    score('CD4_naive_T', naive_T=3.1, homing=1.3, resting_T=0.6,
          CD4=0.5, memory_T=-1.7, helper_memory=-0.35, GZMK=-0.8,
          effector=-0.8, cytotoxic=-0.7, CD8B=-2.0, CD8A=-0.8)
    bias('CD4_naive_T', 0.3)
    score('CD4_TCM', naive_T=1.1, homing=1.5, memory_T=1.8,
          IL7R=1.0, helper_memory=0.6, CD4=0.5, GZMK=-0.9,
          effector=-1.2, cytotoxic=-0.8, CD8B=-2.0, CD8A=-0.7)
    score('CD4_TEM', naive_T=-0.8, homing=-0.8, memory_T=1.3,
          IL7R=0.8, helper_memory=0.4, CD4=0.6, GZMK=2.0,
          effector=1.6, CD8B=-2.0, CD8A=-0.7)
    bias('CD4_TEM', -0.6)
    score('CD8_naive_T', naive_T=3.1, homing=1.3, resting_T=0.6,
          CD8B=2.5, CD8A=1.5, CD4=-0.7, memory_T=-1.5,
          GZMK=-0.8, effector=-1.0, cytotoxic=-0.8)
    bias('CD8_naive_T', -0.5)
    score('CD8_TEM', CD8B=2.4, CD8A=1.5, GZMK=1.5, effector=1.7,
          cytotoxic=1.5, memory_T=0.5, naive_T=-0.9, homing=-0.9,
          CD4=-0.6)
    bias('CD8_TEM', -0.2)

    score('Treg', FOXP3=3.4, IL2RA=2.2, CTLA4=2.0, IKZF2=1.7,
          Treg_support=1.2, homing=1.0, naive_T=0.3, memory_T=0.5,
          CD4=0.3, IL7R=-0.8, CD8B=-2.0, CD8A=-1.0, cytotoxic=-1.0)
    bias('Treg', -1.0)
    score('MAIT', SLC4A10=4.2, KLRB1=1.2, MAIT_IL18=1.3,
          MAIT_program=1.6, TRAV1_2=1.0, GZMK=0.6, effector=0.4,
          CD8A=0.3, CD4=-0.6, naive_T=-1.0, homing=-0.6, TRGC=-1.8)
    bias('MAIT', -0.4)
    score('gamma_delta_T', TRDC=4.2, TRGC=5.0, TCR_gd_variable=1.0,
          cytotoxic=0.7, effector=0.4, innate_adaptors=0.3,
          CD8B=-0.8, naive_T=-0.6, SLC4A10=-2.0, MAIT_program=-0.5)
    bias('gamma_delta_T', -0.5)

    def vector(genes):
        row = np.zeros(n_features, dtype=np.float32)
        for gene, value in genes.items():
            if gene in idx:
                row[idx[gene]] += value
        return row

    # For nonnegative input, min(z, 1) = z - relu(z - 1).
    # Thus each capped marker program uses exactly one hidden unit.
    for genes, outputs in programs.values():
        row = vector(genes)
        W0 += outputs[:, None] * row[None, :]
        hidden_rows.append(row)
        hidden_biases.append(-1.0)
        hidden_outputs.append(-outputs)

    def gate(genes, threshold, outputs):
        out = np.zeros(n_classes, dtype=np.float32)
        for name, value in outputs.items():
            if name in ci:
                out[ci[name]] = value
        hidden_rows.append(vector(genes))
        hidden_biases.append(-threshold)
        hidden_outputs.append(out)

    # Strong naive transcription factors relative to memory-associated genes.
    gate({'LEF1': 0.25, 'TCF7': 0.25, 'S100A4': -1/6, 'ANXA1': -1/6},
         0.2, {'CD4_naive_T': 1.2, 'CD8_naive_T': 1.2, 'CD4_TCM': -0.3})
    # Conversely, memory-associated expression with little naive TF signal.
    gate({'S100A4': 1/6, 'ANXA1': 1/6, 'LEF1': -0.25, 'TCF7': -0.25},
         0.25, {'CD4_TCM': 0.7, 'CD4_TEM': 0.5,
                'CD4_naive_T': -0.4, 'CD8_naive_T': -0.4})
    # Effector expression relative to lymph-node homing.
    gate({'GZMK': 1/3, 'CCL5': 0.2, 'GZMA': 0.25,
          'CCR7': -0.2, 'SELL': -0.2},
         0.55, {'CD4_TEM': 0.9, 'CD8_TEM': 0.8, 'CD4_TCM': -0.5})
    # Regulatory co-expression reinforces the individual regulatory markers.
    gate({'FOXP3': 0.5, 'IL2RA': 0.4, 'CTLA4': 0.4,
          'IKZF2': 1/3, 'IL7R': -1/6},
         0.9, {'Treg': 1.3})
    # Several MAIT markers can compensate for dropout of SLC4A10.
    gate({'SLC4A10': 0.5, 'KLRB1': 1/3, 'ZBTB16': 1/3,
          'IL18RAP': 1/3, 'RORC': 1/3, 'CD4': -0.25,
          'LEF1': -1/6, 'TCF7': -1/6},
         0.9, {'MAIT': 1.3})
    # Effector-memory evidence can persist when a granzyme is not detected.
    gate({'S100A4': 1/6, 'ANXA1': 1/6, 'CCR7': -0.2,
          'SELL': -0.2, 'LEF1': -0.25, 'TCF7': -0.25},
         0.35, {'CD4_TEM': 2.0, 'CD4_TCM': -0.3})
    # Coherent TCR expression argues against both NK populations.
    gate({'CD3D': 1/6, 'CD3E': 1/6, 'CD3G': 1/6,
          'TRAC': 0.125, 'TRBC1': 0.125, 'TRBC2': 0.125},
         0.9, {'NK_CD56dim': -2.0, 'NK_CD56bright': -2.0})
    # TRDC alone occurs in NK cells; accompanying TRGC/CD3 is stronger evidence.
    gate({'TRDC': 1/3, 'TRGC1': 1/3, 'TRGC2': 1/3,
          'CD3D': 0.1, 'CD3E': 0.1, 'CD3G': 0.1},
         1.5, {'gamma_delta_T': 1.5})

    return {
        'W0': W0,
        'b': b,
        'W1': np.stack(hidden_rows).astype(np.float32),
        'b1': np.asarray(hidden_biases, dtype=np.float32),
        'W2': np.stack(hidden_outputs, axis=1).astype(np.float32),
    }
