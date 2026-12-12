"""Hand-specified marker model for breast tissue compartments.

No training, file access, or inference-time adaptation is used.
"""

import numpy as np


def build(features, classes):
    idx = {gene: i for i, gene in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    n = len(features)
    W0 = np.zeros((len(classes), n), dtype=np.float32)
    b = np.zeros(len(classes), dtype=np.float32)
    hidden, offsets, outputs = [], [], []

    def panel(names):
        genes = [g for g in names.split() if g in idx]
        v = np.zeros(n, dtype=np.float32)
        for gene in genes:
            v[idx[gene]] = 1.0 / len(genes)
        return v

    def hinge(v, threshold, effects):
        hidden.append(v)
        offsets.append(-threshold)
        out = np.zeros(len(classes), dtype=np.float32)
        for name, scale in effects.items():
            out[ci[name]] = scale
        outputs.append(out)

    # Epithelial identity shared by luminal and basal breast carcinomas.
    epithelial = panel('EPCAM KRT8 KRT18 KRT19 KRT7 MUC1 TACSTD2 '
                       'ELF3 CLDN3 CLDN4 CLDN7 CDH1 DSP')
    luminal = panel('ESR1 FOXA1 GATA3 AGR2 AGR3 TFF3 SPDEF')
    basal = panel('KRT5 KRT14 KRT17 KRT6A KRT6B KRT15 SFN')
    epithelial_support = panel('MAL2 FXYD3 S100A14 KRTCAP3 TSPAN1')
    E = epithelial + 0.22 * luminal + 0.18 * basal + 0.20 * epithelial_support

    # Matrix production and fibroblast identity, including resting and
    # activated cancer-associated fibroblasts.
    matrix = panel('COL1A1 COL1A2 COL3A1 COL5A1 COL5A2 COL6A1 '
                   'COL6A2 COL6A3 DCN LUM')
    fibroblast = panel('DPT PDGFRA FBLN1 FBLN2 MFAP4 SFRP2 '
                       'COL14A1 C1S C1R AEBP1')
    activated = panel('POSTN FAP CTHRC1 COL12A1')
    resident = panel('DCN LUM DPT FBLN1 C1S C1R C7 CFD')
    S = 0.60 * matrix + 0.30 * resident + 0.15 * fibroblast + 0.05 * activated

    # Pan-lymphocyte identity plus T, B, and plasma-cell support. MHC-II
    # and immunoglobulin expression alone are deliberately insufficient.
    common = panel('PTPRC CD52 LTB CORO1A CD37 RAC2 LAPTM5')
    T = panel('CD3D CD3E TRAC TRBC1 TRBC2 CD2 LCK IL32')
    B = panel('MS4A1 CD79A CD79B CD19 CD22 BANK1')
    plasma = panel('MZB1 JCHAIN TNFRSF17')
    L = 0.55 * common + 0.65 * T + 0.80 * B + 0.15 * plasma
    L += 0.12 * panel('IGKC IGLC2 IGHM')
    # Pan-leukocyte genes can also come from tumour-associated macrophages.
    # Myeloid identity alone is not evidence for a lymphocyte aggregate.
    myeloid = panel('LST1 TYROBP FCER1G AIF1 CSF1R C1QA C1QB C1QC CD68')
    L -= 0.20 * myeloid

    W0[ci['invasive_cancer']] = E
    W0[ci['stroma']] = 1.30 * S - 0.10 * E
    # Aggregates require a concentrated lymphoid program; scattered
    # tumour-infiltrating lymphocytes must not dominate the spot score.
    W0[ci['lymphocytes']] = 0.85 * L - 0.25 * E
    b[ci['invasive_cancer']] = 0.35

    # Strong subtype-specific programs can rescue a carcinoma whose
    # generic epithelial program is modest (especially basal tumours).
    hinge(luminal, 1.5, {'invasive_cancer': 0.20})
    hinge(basal, 1.5, {'invasive_cancer': 0.25})

    # A single captured epithelial transcript is weak evidence. Subtract
    # the first log-expression unit from each core epithelial marker;
    # stronger, coordinated epithelial expression retains its full slope.
    for gene in 'EPCAM KRT8 KRT18 KRT19 KRT7 MUC1 TACSTD2 ELF3 CLDN3 CLDN4 CLDN7 CDH1 DSP'.split():
        if gene in idx:
            v = np.zeros(n, dtype=np.float32)
            v[idx[gene]] = 1.0
            effect = W0[:, idx[gene]].copy()
            W0[:, idx[gene]] -= effect
            hinge(v, 1.0, {name: float(effect[i]) for name, i in ci.items()})

    return {'W0': W0, 'b': b,
            'W1': np.stack(hidden),
            'b1': np.asarray(offsets, dtype=np.float32),
            'W2': np.stack(outputs, axis=1)}
