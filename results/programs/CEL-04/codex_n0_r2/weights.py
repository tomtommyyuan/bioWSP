"""Fixed, knowledge-based immune-cell classifier; no training or data access.

All coefficients below are hand-written.  Capped marker modules implement
redundant, dropout-tolerant lineage evidence.  T-cell state markers then
distinguish the four closely related bead-enriched T-cell populations.
"""

import numpy as np


def build(features, classes):
    names = {
        'B': 'B_cell', 'M': 'CD14_monocyte', 'P': 'CD34_progenitor',
        'K': 'NK_cell', 'TM': 'CD4_memory_T', 'T8': 'CD8_naive_T',
        'T4': 'CD4_naive_T', 'TR': 'Treg',
    }
    genes = {name: i for i, name in enumerate(features)}
    labels = {short: classes.index(full) for short, full in names.items()}
    w0 = np.zeros((len(classes), len(features)), dtype=np.float32)
    bias = np.zeros(len(classes), dtype=np.float32)
    for label, value in {
        'B': -1.5, 'M': -1.6, 'P': -1.1, 'K': -1.8,
        'TM': 0.1, 'T8': -1.5, 'T4': 0.25, 'TR': -0.85,
    }.items():
        bias[labels[label]] = value
    hidden, offsets, readout = [], [], []

    def vectors(markers, effects):
        v = np.zeros(len(features), dtype=np.float32)
        for gene, weight in markers.items():
            if gene in genes:
                v[genes[gene]] += weight
        a = np.zeros(len(classes), dtype=np.float32)
        for label, weight in effects.items():
            a[labels[label]] += weight
        return v, a

    def capped(markers, effects, ceiling):
        # For the nonnegative input, s - relu(s - ceiling) = min(s, ceiling).
        # One hidden unit caps a complete module, including its negative
        # effects on competing lineages.
        v, a = vectors(markers, effects)
        w0[:] += np.outer(a, v)
        hidden.append(v)
        offsets.append(-ceiling)
        readout.append(-a)

    def marker(gene, scale, effects):
        capped({gene: 1.0 / scale}, effects, 1.0)

    def high(gene, start, width, effects):
        # Bounded ramp: clip((x[gene] - start) / width, 0, 1).
        # Used sparingly where abundance, rather than mere detection, matters.
        v, a = vectors({gene: 1.0 / width}, effects)
        hidden.extend([v.copy(), v.copy()])
        offsets.extend([-start / width, -(start + width) / width])
        readout.extend([a, -a])

    # B-cell receptors, transcriptional identity, and antigen presentation.
    capped({'CD79A': .75, 'MS4A1': .9, 'CD79B': .55, 'CD19': .8},
           {'B': 1, 'M': -.18, 'P': -.16, 'K': -.2,
            'TM': -.22, 'T8': -.22, 'T4': -.22, 'TR': -.22}, 8)
    capped({'CD22': .6, 'CD72': .45, 'BANK1': .5, 'BLK': .5,
            'PAX5': .6, 'EBF1': .6, 'FCRLA': .5, 'FCRL1': .5,
            'TNFRSF13C': .45, 'FAM129C': .25, 'LINC00926': .4},
           {'B': 1, 'TM': -.1, 'T8': -.1, 'T4': -.1, 'TR': -.1}, 4)
    capped({'TCL1A': .35, 'VPREB3': .6, 'IGLL5': .4,
            'CD37': .15, 'HLA-DOB': .3}, {'B': 1}, 3)
    capped({'CD74': .3, 'HLA-DRA': .25, 'HLA-DPA1': .1,
            'HLA-DPB1': .1, 'HLA-DQA1': .1, 'HLA-DQB1': .1},
           {'B': .7, 'M': .15, 'TM': -.08, 'T8': -.1, 'T4': -.1}, 4)

    # Classical monocytes.  NK cells share some innate-adaptor genes, so
    # that shared module is weaker than CD14/LYZ/FCN1 and S100-family evidence.
    capped({'CD14': .7, 'LYZ': .65, 'FCN1': .65, 'VCAN': .4},
           {'M': 1, 'B': -.18, 'P': -.1, 'K': -.2,
            'TM': -.3, 'T8': -.3, 'T4': -.3, 'TR': -.3}, 8)
    capped({'S100A8': .5, 'S100A9': .55, 'S100A12': .6},
           {'M': 1, 'K': -.1, 'TM': -.2, 'T8': -.2,
            'T4': -.2, 'TR': -.2}, 5)
    capped({'LST1': .35, 'AIF1': .35, 'CTSS': .3, 'CST3': .25,
            'FCER1G': .15, 'TYROBP': .2},
           {'M': .7, 'K': .25, 'TM': -.25, 'T8': -.25,
            'T4': -.25, 'TR': -.25}, 5)
    capped({'MNDA': .4, 'MS4A7': .4, 'SERPINA1': .3, 'LILRB2': .45,
            'LGALS3': .25, 'CYBB': .3, 'FGL2': .3, 'SPI1': .25,
            'CLEC7A': .3, 'CD68': .2}, {'M': 1}, 4)

    # NK identity combines granules, receptors, and cytotoxic support.
    # CD8A alone is not negative NK evidence: some NK cells express it.
    capped({'GNLY': 1, 'NKG7': .65, 'PRF1': .6, 'GZMB': .6},
           {'K': 1, 'TM': -.18, 'T8': .05, 'T4': -.2, 'TR': -.18}, 9)
    capped({'KLRD1': .7, 'KLRF1': .65, 'KLRC1': .55, 'KLRC2': .55,
            'NCR1': .6, 'NCR3': .45, 'NCAM1': .55, 'SH2D1B': .5},
           {'K': 1, 'TM': -.2, 'T8': -.1, 'T4': -.2, 'TR': -.2}, 5)
    capped({'CTSW': .35, 'CST7': .25, 'CCL5': .25, 'GZMA': .2,
            'GZMH': .35, 'FGFBP2': .45, 'XCL1': .45, 'XCL2': .45,
            'FCGR3A': .25, 'SPON2': .25},
           {'K': .75, 'T8': .25, 'TM': .1, 'T4': -.05, 'TR': -.05}, 5)

    # CD34-enriched cells span stem cells and lineage-primed progenitors.
    capped({'CD34': .95, 'SPINK2': .85, 'GATA2': .8, 'PROM1': .8,
            'HLF': .8, 'CRHBP': .7, 'MLLT3': .65, 'MEIS1': .65},
           {'P': 1, 'B': -.15, 'M': -.2, 'K': -.2,
            'TM': -.22, 'T8': -.22, 'T4': -.22, 'TR': -.22}, 10)
    capped({'SOX4': .4, 'CYTL1': .65, 'PRSS57': .7, 'EGFL7': .6,
            'GPR56': .3, 'KIT': .65, 'FLT3': .5, 'NPDC1': .55,
            'ANGPT1': .6, 'HOXA9': .65, 'ESAM': .6, 'CLEC11A': .5},
           {'P': 1, 'B': -.08, 'M': -.08, 'K': -.08,
            'TM': -.1, 'T8': -.1, 'T4': -.1, 'TR': -.1}, 6)
    capped({'MPO': .6, 'ELANE': .7, 'PRTN3': .6, 'AZU1': .5,
            'CTSG': .5, 'DNTT': .7, 'VPREB1': .65, 'IGLL1': .6,
            'HBA1': .15, 'HBA2': .15, 'HBB': .15, 'GATA1': .5},
           {'P': .85, 'M': .15}, 5)
    capped({'STMN1': .2, 'HMGB2': .15, 'TUBA1B': .12, 'TUBB': .1,
            'H2AFZ': .1, 'NUSAP1': .25, 'TOP2A': .25, 'MKI67': .25},
           {'P': .65}, 2.5)

    # Shared T-lineage evidence contributes equally to all four T classes.
    capped({'CD3D': .55, 'CD3E': .55, 'CD3G': .45,
            'TRAT1': .4, 'BCL11B': .4},
           {'TM': 1, 'T8': 1, 'T4': 1, 'TR': 1,
            'K': -.6, 'B': -.45, 'M': -.45, 'P': -.4}, 6)
    capped({'LCK': .3, 'CD2': .2, 'CD5': .3, 'CD6': .3, 'CD7': .15,
            'GIMAP7': .18, 'GIMAP4': .12, 'GIMAP5': .12},
           {'TM': .55, 'T8': .55, 'T4': .55, 'TR': .55, 'K': .1}, 3)

    # Secondary state modules have limited influence, since none is specific
    # enough to determine a T-cell subtype on its own.
    capped({'BACH2': .25, 'NOSIP': .12, 'FHIT': .25, 'PIK3IP1': .18,
            'LDHB': .08, 'SELL': .23, 'S1PR1': .2, 'KLF2': .12,
            'SATB1': .18, 'BCL2': .12, 'RASGRP2': .15, 'TESPA1': .14,
            'CAMK4': .12, 'SCML1': .18, 'TSHZ2': .2, 'LINC00402': .25},
           {'TM': -.2, 'T8': .6, 'T4': .6, 'TR': .05}, 4)
    capped({'ITGB1': .18, 'CD44': .18, 'CCR6': .3, 'CXCR3': .18,
            'GPR183': .4, 'IL4R': .2, 'RORA': .23, 'LMNA': .15,
            'LIMS1': .15, 'S100A10': .08},
           {'TM': .7, 'T8': -.08, 'T4': -.2, 'TR': .2}, 3)
    capped({'IKZF4': .45, 'LRRC32': .4, 'FCRL3': .4, 'CCR4': .3,
            'CCR8': .4, 'ENTPD1': .3, 'LAYN': .3, 'LAIR2': .45,
            'EBI3': .25, 'DUSP4': .2, 'BATF': .2, 'MAF': .15,
            'IL10': .3, 'PIM2': .12},
           {'TR': 1, 'TM': .05, 'T8': -.15, 'T4': -.15}, 3.5)

    # A transcript detected at a few log-normalized units is substantial
    # evidence.  Saturation limits depth effects and isolated extreme counts.
    marker('CD8B', 3.2, {'T8': 6, 'TM': -1.6, 'T4': -2.2,
                         'TR': -1.9, 'K': -.8})
    marker('CD8A', 3.5, {'T8': 4.2, 'TM': -1.1, 'T4': -1.5,
                         'TR': -1.2, 'K': .25})
    marker('CD4', 3, {'T4': 1.8, 'TM': 1.6, 'TR': 1.4, 'T8': -1.1})
    marker('CCR7', 3, {'T4': 1.7, 'T8': 1.1, 'TM': .25, 'TR': .1})
    marker('LEF1', 3.2, {'T4': 1.9, 'T8': 2, 'TM': -.5, 'TR': -.4})
    marker('TCF7', 3.2, {'T4': 1.4, 'T8': 1.5, 'TM': -.1})
    marker('MAL', 3.2, {'T4': 1.5, 'T8': .7, 'TM': -.1, 'TR': .15})
    marker('LTB', 4, {'T4': .65, 'T8': .5, 'TM': .5, 'TR': .8, 'B': .1})
    marker('IL7R', 3.6, {'TM': 2, 'T4': .8, 'T8': .35, 'TR': -1.7})
    marker('AQP3', 3, {'TM': 1.2, 'T4': .95, 'T8': -.3, 'TR': -.3})
    marker('CD40LG', 3, {'TM': 1.8, 'T4': .5, 'T8': -.5, 'TR': -.65})
    marker('KLRB1', 3, {'TM': 1.6, 'T4': -.4, 'T8': -.2, 'TR': .15})
    marker('ANXA1', 3.5, {'TM': 1.1, 'T4': -.3})
    marker('GZMK', 3.5, {'TM': 1, 'T4': -.6, 'T8': .65, 'TR': -.4, 'K': .2})
    marker('S100A4', 4, {'TM': 1.8, 'TR': .9, 'T4': -.9, 'T8': -.55})
    marker('S100A6', 4.2, {'TM': 1, 'TR': .55, 'T4': -.5, 'T8': -.25})
    marker('IL32', 4.5, {'TM': .75, 'TR': 1.3, 'T4': -.15, 'T8': .15})
    marker('LGALS1', 4, {'TR': 1, 'TM': .2, 'T4': -.35, 'T8': -.05, 'K': .1})
    marker('FOXP3', 3, {'TR': 5.6, 'TM': -.3, 'T4': -.6, 'T8': -.6})
    marker('IL2RA', 3, {'TR': 4.7, 'TM': -.2, 'T4': -.5, 'T8': -.5})
    marker('CTLA4', 3, {'TR': 4.3, 'TM': .15, 'T4': -.45, 'T8': -.45})
    marker('TIGIT', 3, {'TR': 2.9, 'TM': .2, 'T8': .15, 'T4': -.4, 'K': .05})
    marker('IKZF2', 3, {'TR': 3, 'TM': -.1, 'K': .05})
    marker('TNFRSF18', 3, {'TR': 3.4, 'TM': .1, 'T4': -.35, 'T8': -.35})
    marker('TNFRSF4', 3, {'TR': 2.2, 'TM': .4, 'T4': -.25, 'T8': -.25})
    marker('RTKN2', 3, {'TR': 1.7, 'T4': .4, 'T8': -.35})
    marker('ICOS', 3, {'TR': 1.9, 'TM': .7, 'T4': -.2, 'T8': -.15})
    marker('GATA3', 3, {'T4': .4, 'TM': .6, 'TR': .9, 'T8': -.3})

    # Small abundance corrections distinguish memory/activated and regulatory
    # states from naive cells without making ubiquitous genes decisive.
    high('IL32', 3, 2.5, {'TR': 2.4, 'TM': .25, 'T4': -.6, 'T8': -.2})
    high('LGALS1', 2.8, 2.2, {'TR': 1.2, 'TM': .1, 'T4': -.3, 'T8': -.1})
    high('S100A4', 2.5, 2.5, {'TM': 1.1, 'TR': .7, 'T4': -.7, 'T8': -.35})
    high('S100A6', 3, 2.5, {'TM': .5, 'TR': .3, 'T4': -.3, 'T8': -.15})

    marker('CD27', 3.2, {'TR': .6, 'T4': .3, 'T8': .3, 'TM': .1})
    marker('CD28', 3.2, {'TR': .5, 'T4': .35, 'T8': .1, 'TM': .3})
    marker('NELL2', 3.2, {'T8': .65, 'T4': .45, 'TM': -.2, 'TR': -.2})

    # Quiescent naive lymphocytes often devote a large transcript fraction to
    # ribosomal proteins.  This deliberately weak, bounded term only helps
    # when more specific state markers have dropped out.
    ribosomal = ('RPL3 RPL5 RPL7 RPL9 RPL10 RPL11 RPL13 RPL13A RPL18 '
                 'RPL19 RPL21 RPL23 RPL26 RPL27 RPL30 RPL32 RPL34 RPL35 '
                 'RPL36 RPLP0 RPLP1 RPLP2 RPS3 RPS4X RPS6 RPS7 RPS8 '
                 'RPS9 RPS10 RPS12 RPS14 RPS15A RPS16 RPS18 RPS19 '
                 'RPS20 RPS21 RPS23 RPS24 RPS27 RPS28 RPS29').split()
    capped({g: 1.0 / len(ribosomal) for g in ribosomal},
           {'T4': .24, 'T8': .24, 'TM': -.06, 'TR': -.06}, 4)

    return {
        'W0': w0,
        'b': bias,
        'W1': np.stack(hidden).astype(np.float32),
        'b1': np.asarray(offsets, dtype=np.float32),
        'W2': np.stack(readout, axis=1).astype(np.float32),
    }
