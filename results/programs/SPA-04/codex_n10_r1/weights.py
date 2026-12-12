import numpy as np


def build(features, classes):
    """Hand-specified tissue programs; no fitted parameters or external state."""
    idx = {g: i for i, g in enumerate(features)}
    ci = {c: i for i, c in enumerate(classes)}
    n = len(features)

    def panel(spec):
        v = np.zeros(n, dtype=np.float64)
        total = sum(weight for gene, weight in spec.items() if gene in idx)
        for gene, weight in spec.items():
            if gene in idx:
                v[idx[gene]] += weight / total
        return v

    def equal(names):
        return panel(dict.fromkeys(names.split(), 1.0))

    # Epithelial structure and polarity are shared across breast cancer subtypes.
    epithelial = panel({
        'EPCAM': 2.0, 'KRT8': 1.4, 'KRT18': 1.4, 'KRT19': 1.5,
        'KRT7': 0.7, 'MUC1': 0.7, 'CDH1': 1.0, 'CLDN3': 0.8,
        'CLDN4': 1.0, 'CLDN7': 0.6, 'TACSTD2': 0.9, 'ELF3': 0.8,
        'DSP': 0.7, 'MAL2': 0.7, 'AGR2': 0.9,
    })
    luminal = equal('TFF1 TFF3 SCGB2A2 SCGB2A1 PIP AGR3 GATA3 FOXA1 ESR1')
    basal = equal('KRT5 KRT14 KRT17 KRT6A KRT6B KRT16 SFN')

    # Matrix-producing fibroblasts dominate the connective-tissue compartment.
    matrix = panel({
        'COL1A1': 1.5, 'COL1A2': 1.5, 'COL3A1': 1.3, 'DCN': 1.5,
        'LUM': 1.5, 'COL6A1': 0.6, 'COL6A2': 0.6, 'COL6A3': 0.6,
        'FBLN1': 0.7, 'DPT': 0.5, 'COL5A1': 0.4, 'PDGFRA': 0.4,
    })
    activated_stroma = equal('SPARC BGN COL12A1 FAP POSTN CTHRC1 SFRP2')
    vascular = equal('VWF PECAM1 CDH5 RAMP2 PLVAP RGS5')

    # Broad lymphoid markers plus alternative T- and B-cell programs.
    pan_lymphoid = panel({
        'PTPRC': 1.5, 'CD52': 1.2, 'CORO1A': 1.0, 'CD37': 1.0,
        'LTB': 1.0, 'CD53': 0.6, 'ARHGAP15': 0.7,
    })
    t_cells = panel({
        'CD3D': 1.5, 'CD3E': 1.5, 'CD3G': 0.7, 'TRAC': 1.3,
        'TRBC1': 0.6, 'TRBC2': 1.0, 'CD2': 1.0, 'CD7': 0.7,
        'LCK': 0.7, 'IL7R': 0.5,
    })
    b_cells = panel({
        'MS4A1': 1.5, 'CD79A': 1.5, 'CD79B': 1.0, 'CD19': 0.5,
        'CD22': 0.5, 'POU2AF1': 0.7, 'BANK1': 0.7, 'BLK': 0.5,
    })
    lymphoid_support = equal('CD74 HLA-DRA CXCL13 CCL19')
    plasma = equal('MZB1 JCHAIN DERL3 TNFRSF17')

    w0 = np.zeros((len(classes), n), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    hidden, offsets, outputs = [], [], []

    def hinge(v, threshold, target, scale):
        hidden.append(v)
        offsets.append(-threshold)
        out = np.zeros(len(classes), dtype=np.float64)
        out[ci[target]] = scale
        outputs.append(out)

    cancer, stroma, lymphocytes = (ci[c] for c in
                                  ('invasive_cancer', 'stroma', 'lymphocytes'))
    w0[cancer] = 1.30 * epithelial + 0.25 * luminal
    b[cancer] = 0.20
    hinge(basal - luminal, 0.0, 'invasive_cancer', 0.25)
    w0[stroma] = 1.45 * matrix + 0.10 * activated_stroma + 0.10 * vascular
    b[stroma] = 0.05
    w0[lymphocytes] = (1.10 * pan_lymphoid + 1.20 * t_cells
                      + 0.15 * lymphoid_support)
    b[lymphocytes] = 0.05
    hinge(b_cells - t_cells, 0.0, 'lymphocytes', 1.20)
    hinge(plasma, 1.0, 'lymphocytes', 0.15)
    return {
        'W0': w0, 'b': b, 'W1': np.stack(hidden),
        'b1': np.array(offsets), 'W2': np.stack(outputs, axis=1),
    }
