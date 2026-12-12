import numpy as np

# Hand-written classifier for Baron et al. 2016 human pancreas (inDrop) cell types.
# x[g] = ln(1 + 1e4 * count/total).  Typical values: 1 UMI ~ 1, highly expressed
# marker 3-5, hormones/digestive enzymes in their own cell type 6-9.
#
# Structure:
#  * Linear part (W0): for each class a weighted mean of the log-expression of a
#    panel of marker genes (robust to dropouts because many genes are averaged),
#    plus a few negative weights for markers of competing lineages.
#  * Hidden layer: thresholded "dominant transcript" units, relu(x_g - T), for the
#    hormones and digestive enzymes.  The threshold removes ambient (soup) RNA,
#    which in islet preps is mostly INS/GCG/PRSS1/REG1A etc. and reaches only
#    ~1-3 in log units in foreign cells, while the true producer is at 6-9.

ENDO = ['CHGA', 'CHGB', 'SCG5', 'SCG2', 'SCG3', 'PCSK1N', 'PCSK2', 'NKX2-2', 'PAX6',
        'ISL1', 'NEUROD1', 'PTPRN', 'CPE', 'INSM1', 'RFX6', 'SCGN', 'SNAP25', 'CHGA',
        'BEX1', 'TTR', 'RBP4']

MARKERS = {
    'alpha': {
        'GCG': 1.0, 'TTR': 1.0, 'IRX2': 1.5, 'ARX': 1.5, 'LOXL4': 1.5, 'TM4SF4': 1.0,
        'GC': 1.5, 'CRYBA2': 1.5, 'PCSK2': 1.0, 'FEV': 1.0, 'MAFB': 1.0, 'TMEM236': 1.0,
        'KCTD12': 0.8, 'FAP': 0.8, 'SLC7A2': 0.8, 'DPP4': 0.8, 'POU3F4': 1.0, 'PLCE1': 0.8,
        'SMARCA1': 0.5, 'GLS': 0.5, 'CHGB': 0.5,
    },
    'beta': {
        'INS': 1.0, 'IAPP': 1.0, 'MAFA': 1.0, 'NPTX2': 1.5, 'HADH': 1.0, 'ADCYAP1': 1.5,
        'PFKFB2': 1.0, 'G6PC2': 1.5, 'DLK1': 1.5, 'NKX6-1': 1.0, 'PDX1': 1.0,
        'ERO1B': 1.0, 'ERO1LB': 1.0,  # whichever symbol the annotation uses
        'SLC2A2': 0.8, 'ENTPD3': 1.0, 'HHATL': 1.0,
        'PCSK1': 0.8, 'SORL1': 0.5, 'MEG3': 0.8, 'GSN': 0.3, 'RGS16': 0.5, 'PRUNE2': 0.5,
        'SCGB2A1': 0.5, 'GAD2': 0.5, 'PPP1R1A': 0.8, 'ABCC8': 0.5,
    },
    'delta': {
        'SST': 1.0, 'HHEX': 2.0, 'LEPR': 1.5, 'RBP4': 1.0, 'BCHE': 1.5, 'CASR': 1.0,
        'GHSR': 1.0, 'PCSK1': 0.5, 'LY6H': 0.8, 'ISL1': 0.5, 'SEC11C': 0.5,
        'UNC5B': 0.8, 'PRG4': 0.5, 'EDN3': 0.8, 'POU3F1': 0.8, 'BAIAP3': 0.8,
        'FRZB': 0.5, 'CRH': 0.8,
    },
    'gamma': {
        'PPY': 1.0, 'SERTM1': 1.5, 'CARTPT': 1.0, 'ETV1': 1.0, 'AQP3': 1.0,
        'MEIS2': 0.8, 'ID4': 0.8, 'THSD7A': 1.0, 'PRG4': 1.0, 'SLITRK6': 1.0,
        'ARX': 0.5, 'ABCC9': 0.8, 'CHN2': 0.8, 'PTGFR': 0.8,
        'SPOCK1': 0.5, 'ENTPD2': 0.8, 'TM4SF4': 0.3,
    },
    'acinar': {
        'PRSS1': 2.0, 'CPA1': 1.5, 'CELA3A': 1.5, 'CELA3B': 1.0, 'CTRB1': 1.5, 'CTRB2': 1.5,
        'PNLIP': 1.5, 'CPB1': 1.5, 'REG1A': 0.3, 'SPINK1': 0.3, 'CTRC': 1.5, 'GP2': 1.5,
        'CEL': 1.5, 'PLA2G1B': 1.5, 'SYCN': 1.5, 'CUZD1': 1.0, 'CLPS': 1.5, 'CPA2': 1.5,
        'CELA2A': 1.5, 'CELA2B': 1.0, 'PRSS2': 1.0, 'PRSS3': 1.0, 'PNLIPRP1': 1.5,
        'PNLIPRP2': 1.0, 'KLK1': 1.0, 'RBPJL': 1.0, 'PTF1A': 1.0, 'BHLHA15': 1.0,
        'AQP8': 1.0, 'SERPINI2': 1.0, 'TMED6': 0.5, 'GATM': 0.5, 'REG1B': 0.5,
    },
    'ductal': {
        'KRT19': 2.0, 'KRT7': 1.5, 'SOX9': 1.0, 'CFTR': 1.5, 'MMP7': 1.5, 'SPP1': 1.5,
        'TFF1': 1.0, 'ANXA4': 1.0, 'LCN2': 1.0, 'SERPINA3': 1.0, 'CLDN4': 1.0,
        'AMBP': 1.0, 'KRT23': 1.0, 'ONECUT2': 0.8, 'TSPAN8': 1.0, 'CEACAM6': 0.8,
        'DCDC2': 1.0, 'BICC1': 1.0, 'MUC1': 1.0, 'SLC4A4': 1.0, 'CA2': 1.0,
        'FXYD2': 0.8, 'CLDN1': 0.8, 'ANXA3': 0.8,
        'TACSTD2': 1.0, 'SLC3A1': 0.8, 'CXCL17': 0.8, 'MUC13': 0.8, 'KRT80': 0.5,
        'LGALS4': 0.8, 'PDLIM3': 0.3, 'ELF3': 0.8, 'HNF1B': 0.8, 'ASPHD1': 0.5,
        'SCTR': 1.0, 'TFF2': 0.5, 'TFF3': 0.5, 'CRP': 0.5, 'PIGR': 0.8,
    },
    'endothelial': {
        'PECAM1': 1.5, 'PLVAP': 2.0, 'VWF': 1.5, 'CD93': 1.5, 'ESAM': 1.5, 'FLT1': 1.5,
        'KDR': 1.5, 'CDH5': 1.5, 'SOX18': 1.0, 'EGFL7': 1.0, 'ENG': 1.0, 'EMCN': 1.0,
        'ROBO4': 1.0, 'TIE1': 1.0, 'TEK': 1.0, 'CLDN5': 1.0, 'ICAM2': 1.0, 'CD34': 1.0,
        'PODXL': 0.8, 'CALCRL': 1.0, 'MMRN2': 1.0, 'S1PR1': 0.8, 'ECSCR': 1.0,
        'GNG11': 0.8, 'RAMP2': 0.8, 'SPARCL1': 0.5, 'CAV1': 0.5, 'HSPG2': 0.5,
        'ACVRL1': 1.0, 'NOTCH4': 0.8, 'PASK': 0.3, 'CXCR4': 0.3, 'ESM1': 0.8,
        'RGCC': 0.5, 'CA4': 0.5, 'SLCO2A1': 0.5, 'ERG': 1.0, 'FLI1': 0.5,
    },
    'stellate': {
        'COL1A1': 2.0, 'COL1A2': 2.0, 'COL3A1': 2.0, 'SPARC': 1.0, 'PDGFRB': 1.5,
        'RGS5': 1.0, 'TIMP1': 0.5, 'FN1': 0.8, 'BGN': 1.0, 'COL6A2': 1.0, 'COL6A1': 1.0,
        'COL6A3': 1.0, 'LUM': 1.0, 'DCN': 1.0, 'PDGFRA': 1.0, 'MMP2': 1.0, 'CALD1': 0.8,
        'TAGLN': 1.0, 'ACTA2': 1.0, 'MYL9': 0.8, 'NOTCH3': 1.0, 'COL5A1': 1.0,
        'COL5A2': 1.0, 'COL4A1': 0.5, 'COL4A2': 0.5, 'COL15A1': 0.8, 'THY1': 1.0,
        'CDH11': 1.0, 'SFRP2': 0.8, 'FBN1': 0.8, 'POSTN': 0.8, 'IGFBP5': 0.5,
        'IGFBP7': 0.3, 'C11orf96': 0.5, 'TPM2': 0.8, 'ADAMTS12': 0.5, 'LAMA4': 0.5,
        'NDUFA4L2': 0.5, 'FABP4': 0.3, 'ESM1': 0.0, 'GJA4': 0.5, 'HIGD1B': 0.5,
        'SFRP4': 0.5, 'MFAP4': 0.5, 'COL18A1': 0.3,
    },
}

ENDO_CLASSES = ['alpha', 'beta', 'delta', 'gamma']

# Dominant transcripts: (gene, class, threshold, weight)
DOMINANT = [
    ('GCG', 'alpha', 4.5, 1.0),
    ('INS', 'beta', 4.5, 1.0),
    ('SST', 'delta', 4.5, 1.0),
    ('PPY', 'gamma', 4.5, 1.0),
    ('IAPP', 'beta', 3.0, 0.5),
    ('PRSS1', 'acinar', 6.0, 0.5),
    ('CPA1', 'acinar', 5.0, 0.5),
    ('CELA3A', 'acinar', 5.0, 0.5),
    ('CTRB2', 'acinar', 5.0, 0.5),
    ('SPP1', 'ductal', 3.5, 0.3),
    ('KRT19', 'ductal', 3.0, 0.3),
]

# Clearly non-endocrine lineage markers (ductal, endothelial, stellate), used to gate
# the hormone units.  Genes shared with islet endocrine cells are left out.
GATE_PANELS = [
    ['KRT19', 'KRT7', 'SOX9', 'CFTR', 'MMP7', 'SPP1', 'ANXA4', 'CLDN4', 'TACSTD2',
     'DCDC2', 'BICC1', 'SLC4A4', 'MUC1', 'ANXA3', 'KRT23', 'SCTR', 'LCN2', 'SERPINA3'],
    ['PECAM1', 'PLVAP', 'VWF', 'CD93', 'ESAM', 'FLT1', 'KDR', 'CDH5', 'SOX18', 'EGFL7',
     'ENG', 'EMCN', 'CLDN5', 'ICAM2', 'CD34', 'ERG', 'ROBO4', 'TIE1'],
    ['COL1A1', 'COL1A2', 'COL3A1', 'PDGFRB', 'BGN', 'COL6A1', 'COL6A2', 'COL6A3', 'LUM',
     'DCN', 'PDGFRA', 'MMP2', 'TAGLN', 'ACTA2', 'NOTCH3', 'COL5A1', 'THY1', 'CDH11',
     'FBN1', 'POSTN'],
]
GATE_SCALE = 3.0

MARKER_SCALE = 6.0  # weight of the marker-panel mean in the logit
ENDO_SCALE = 3.0     # weight of the shared endocrine-panel mean for endocrine classes
DOM_SCALE = 2.0      # weight of dominant-transcript hidden units


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    C, G = len(classes), len(features)
    cidx = {c: i for i, c in enumerate(classes)}
    W0 = np.zeros((C, G))
    b = np.zeros(C)

    # Marker panels (weighted mean of the genes present).
    for c, m in MARKERS.items():
        genes = [(g, w) for g, w in m.items() if g in idx and w > 0]
        tot = sum(w for _, w in genes)
        for g, w in genes:
            W0[cidx[c], idx[g]] += MARKER_SCALE * w / tot

    # Shared endocrine panel: endocrine vs non-endocrine.
    endo = sorted(set(g for g in ENDO if g in idx))
    for c in ENDO_CLASSES:
        for g in endo:
            W0[cidx[c], idx[g]] += ENDO_SCALE / len(endo)

    # Gate: evidence for a non-endocrine lineage (sum of lineage-panel means).
    gate = np.zeros(G)
    for lst in GATE_PANELS:
        gl = [g for g in lst if g in idx]
        for g in gl:
            gate[idx[g]] += 1.0 / len(gl)

    # Acinar enzyme transcripts are the other big ambient component: let ductal,
    # endothelial or stellate evidence count against the acinar logit.
    W0[cidx['acinar']] -= 2.0 * gate

    # Hidden layer: thresholded dominant transcripts.  Hormone units are switched
    # off by non-endocrine lineage evidence, so ambient hormone in ductal,
    # endothelial or stellate cells cannot outvote their own markers.
    dom = [d for d in DOMINANT if d[0] in idx]
    H = len(dom)
    W1 = np.zeros((H, G))
    b1 = np.zeros(H)
    W2 = np.zeros((C, H))
    for h, (g, c, t, w) in enumerate(dom):
        if c in ENDO_CLASSES or c == 'acinar':
            W1[h] -= GATE_SCALE * gate
        W1[h, idx[g]] += 1.0
        b1[h] = -t
        W2[cidx[c], h] = DOM_SCALE * w

    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
