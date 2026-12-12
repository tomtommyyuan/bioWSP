import numpy as np


def build(features, classes):
    """Hand-written breast tissue programs; no data access or fitted parameters.

    All signature weights, thresholds, and class coefficients below are fixed
    biological judgments. Inputs are the log1p normalized expression in TASK.md.
    """
    idx = {gene: i for i, gene in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    cancer = ci['invasive_cancer']
    stroma = ci['stroma']
    lymph = ci['lymphocytes']
    n = len(features)
    W0 = np.zeros((len(classes), n), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    hidden, offsets, outputs = [], [], []

    def signature(spec):
        """Weighted average over named, available genes (not over observations)."""
        if isinstance(spec, str):
            spec = {gene: 1.0 for gene in spec.split()}
        v = np.zeros(n, dtype=np.float64)
        for gene, weight in spec.items():
            if gene in idx:
                v[idx[gene]] = weight
        total = v.sum()
        if total:
            v /= total
        return v

    def hinge(v, threshold, target, coefficient):
        hidden.append(v.copy())
        offsets.append(-threshold)
        out = np.zeros(len(classes), dtype=np.float64)
        out[target] = coefficient
        outputs.append(out)

    def bounded(v, low, high, target, coefficient):
        # coefficient * min(max(v @ x - low, 0), high - low).
        # A noise floor discounts weak/ambient expression; the upper hinge
        # prevents one highly expressed program from growing without bound.
        hinge(v, low, target, coefficient)
        hinge(v, high, target, -coefficient)

    def shared(a, z, target, coefficient):
        # min(a @ x, z @ x) = a @ x - relu((a-z) @ x).
        # This requires both sources of evidence, using only one hidden layer.
        W0[target] += coefficient * a
        hinge(a - z, 0.0, target, -coefficient)

    keratin = signature({'KRT8': .34, 'KRT18': .30, 'KRT19': .36})
    epithelial = signature({
        'EPCAM': .23, 'MUC1': .13, 'KRT7': .10, 'CDH1': .10,
        'CLDN4': .09, 'CLDN3': .06, 'CLDN7': .04, 'TACSTD2': .07,
        'ELF3': .06, 'DSP': .04, 'MAL2': .04, 'SPINT1': .04,
    })
    luminal = signature({
        'AGR2': .18, 'TFF3': .14, 'TFF1': .10, 'GATA3': .10,
        'FOXA1': .08, 'SCGB2A2': .08, 'SCGB1D2': .05, 'PIP': .05,
        'SLC39A6': .07, 'ERBB3': .05, 'CA12': .05, 'AGR3': .05,
    })
    basal = signature({
        'KRT5': .22, 'KRT14': .20, 'KRT17': .25, 'KRT6A': .06,
        'KRT6B': .04, 'KRT16': .05, 'SFN': .10, 'KRT15': .08,
    })

    matrix = signature({
        'COL1A1': .14, 'COL1A2': .14, 'COL3A1': .12,
        'DCN': .16, 'LUM': .14,
        'COL6A1': .05, 'COL6A2': .05, 'COL6A3': .05,
        'DPT': .05, 'FBLN1': .04, 'COL5A1': .03, 'COL5A2': .03,
    })
    fibroblast = signature({
        'PDGFRA': .10, 'COL14A1': .10, 'COL15A1': .05,
        'SFRP2': .10, 'SFRP4': .06, 'ISLR': .08, 'OGN': .07,
        'PI16': .05, 'MFAP4': .07, 'MFAP5': .07, 'AEBP1': .07,
        'FAP': .05, 'POSTN': .05, 'CTHRC1': .04, 'MMP2': .04,
    })
    endothelial = signature(
        'PECAM1 VWF CDH5 EMCN KDR ESAM RAMP2 PLVAP CLDN5 EGFL7'
    )
    mural = signature('RGS5 PDGFRB CSPG4 NOTCH3 ACTA2 TAGLN MYL9 MYH11 CNN1')

    leukocyte = signature({
        'PTPRC': .20, 'CORO1A': .15, 'CD37': .15, 'CD53': .10,
        'CD52': .15, 'LTB': .15, 'RAC2': .05, 'LAPTM5': .05,
    })
    t_cell = signature({
        'CD3D': .22, 'CD3E': .17, 'TRAC': .18, 'CD2': .10,
        'CD7': .08, 'LCK': .08, 'TRBC1': .05, 'TRBC2': .05,
        'IL7R': .04, 'CD8A': .03,
    })
    b_cell = signature({
        'CD79A': .25, 'MS4A1': .22, 'CD79B': .18, 'CD19': .08,
        'CD22': .08, 'BANK1': .06, 'BLK': .04, 'CD72': .04,
        'PAX5': .03, 'SPIB': .02,
    })
    plasma = signature({'JCHAIN': .35, 'MZB1': .30, 'DERL3': .20, 'TNFRSF17': .15})
    immunoglobulin = signature({
        'IGKC': .30, 'IGLC2': .15, 'IGLC3': .10, 'IGHG1': .15,
        'IGHG3': .05, 'IGHA1': .10, 'IGHM': .10, 'IGHG2': .05,
    })
    antigen = signature({
        'CD74': .40, 'HLA-DRA': .25, 'HLA-DRB1': .15,
        'HLA-DPA1': .10, 'HLA-DPB1': .10,
    })
    cytotoxic = signature('NKG7 GNLY CCL5 CTSW GZMA')
    tls = signature({'CCL19': .40, 'CCL21': .20, 'CXCL13': .40})
    myeloid = signature({
        'LST1': .15, 'TYROBP': .15, 'FCER1G': .10, 'AIF1': .10,
        'CSF1R': .10, 'CD68': .10, 'CD163': .05, 'MS4A7': .10,
        'C1QA': .05, 'C1QB': .05, 'C1QC': .05,
    })

    # Cancer includes epithelial spots mixed with fibroblasts or lymphocytes.
    # Two independent epithelial programs therefore provide a sizeable bonus.
    # Luminal and basal programs cover ER-positive and triple-negative cancers.
    b[cancer] = .25
    bounded(keratin, .35, 4.50, cancer, .90)
    bounded(epithelial, .20, 3.50, cancer, .70)
    bounded(luminal, .25, 3.50, cancer, .35)
    bounded(basal, .20, 3.50, cancer, .60)
    shared(keratin, 1.60 * epithelial, cancer, .50)
    bounded(.65 * keratin + .35 * epithelial, 1.20, 3.20, cancer, .35)

    # Several matrix families plus fibroblast identity support stroma.
    # Vascular and mural genes add weaker evidence for connective tissue.
    b[stroma] = .05
    bounded(matrix, .20, 4.50, stroma, .90)
    bounded(fibroblast, .20, 3.00, stroma, .28)
    bounded(endothelial, .30, 3.00, stroma, .20)
    bounded(mural, .30, 3.50, stroma, .15)

    # A T-rich or B-rich aggregate must not require the other lineage.
    # The absolute-difference bonus rewards the stronger lineage while still
    # retaining evidence from both lineages in a mixed TLS.
    b[lymph] = -.35
    bounded(leukocyte, .20, 3.50, lymph, .65)
    bounded(t_cell, .15, 3.50, lymph, .75)
    bounded(b_cell, .15, 3.50, lymph, .75)
    hinge(t_cell - b_cell, 0.0, lymph, .25)
    hinge(b_cell - t_cell, 0.0, lymph, .25)
    bounded(plasma, .30, 3.50, lymph, .65)
    bounded(cytotoxic, .30, 3.00, lymph, .15)

    # HLA-II can be expressed by inflamed cancer or macrophages; antibodies can
    # be abundant from a few plasma cells. These signals need lineage support.
    shared(antigen, t_cell + 2.0 * b_cell, lymph, .15)
    shared(immunoglobulin, 2.0 * plasma, lymph, .20)
    shared(tls, t_cell + b_cell, lymph, .20)
    hinge(myeloid - t_cell - b_cell, .50, lymph, -.25)

    return {
        'W0': W0,
        'b': b,
        'W1': np.stack(hidden),
        'b1': np.asarray(offsets, dtype=np.float64),
        'W2': np.stack(outputs, axis=1),
    }
