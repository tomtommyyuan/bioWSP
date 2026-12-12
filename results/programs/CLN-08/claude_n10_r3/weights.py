import numpy as np

# Hand-set linear model: score = viral evidence - bacterial evidence.
# Each module is a weighted mean of z-scored genes, so each contributes on a comparable scale.

# Type I interferon-stimulated genes: induced in blood leukocytes by respiratory viruses,
# low in bacterial pneumonia. IFI27 / IFI44L / RSAD2 / ISG15 / SIGLEC1 are the most
# discriminating in published viral-vs-bacterial signatures, so they get extra weight.
VIRAL_ISG = {
    'IFI27': 2.0, 'IFI44L': 2.0, 'RSAD2': 2.0, 'ISG15': 1.5, 'SIGLEC1': 1.5,
    'IFI44': 1.5, 'IFIT1': 1.5, 'IFIT3': 1.0, 'IFIT2': 1.0, 'IFIT5': 0.5,
    'MX1': 1.5, 'MX2': 1.0, 'OAS1': 1.0, 'OAS2': 1.0, 'OAS3': 1.0, 'OASL': 1.0,
    'HERC5': 1.5, 'HERC6': 1.0, 'LY6E': 1.0, 'IFI6': 1.5, 'USP18': 1.0,
    'XAF1': 1.0, 'SERPING1': 1.0, 'LAMP3': 1.0, 'SPATS2L': 0.5, 'IFI35': 0.5,
    'RTP4': 1.0, 'DDX58': 0.5, 'DDX60': 1.0, 'IFIH1': 0.5, 'PLSCR1': 0.5,
    'TRIM22': 0.5, 'LGALS3BP': 0.5, 'EIF2AK2': 0.5, 'IRF7': 0.5, 'BST2': 0.5,
    'SAMD9': 0.5, 'SP110': 0.5, 'HESX1': 0.5, 'OTOF': 0.5,
}
# Non-ISG genes reported higher in viral than bacterial infection (Sweeney et al. 2015).
VIRAL_OTHER = {'JUP': 1.0, 'LAX1': 1.0}

# Neutrophil activation / emergency granulopoiesis / acute-phase genes: up in bacterial infection.
BACT = {
    'HK3': 1.5, 'TNIP1': 1.0, 'GPAA1': 0.5, 'CTSB': 1.0,          # Sweeney bacterial-up
    'CD177': 1.5, 'MMP8': 1.5, 'ARG1': 1.0, 'ANXA3': 1.0, 'IL1R2': 1.0,
    'HP': 1.0, 'ORM1': 1.0, 'MMP9': 1.0, 'S100A12': 1.0, 'TLR5': 0.5,
    'KCNJ15': 0.5, 'ALPL': 1.0, 'PFKFB3': 0.5, 'SLC2A3': 0.5, 'VNN1': 0.5,
    'IL18R1': 0.5, 'IL18RAP': 0.5, 'DYSF': 0.5, 'SEMA6B': 0.5, 'CD163': 0.5,
    'FFAR2': 0.5, 'NAMPT': 0.5, 'SOCS3': 0.5,
    'LCN2': 1.0, 'CEACAM8': 1.0, 'OLFM4': 0.5, 'LTF': 0.5, 'CAMP': 0.5,
    'DEFA4': 0.5, 'CD24': 0.5,
}
# Antigen presentation / naive lymphocyte genes: depressed in bacterial sepsis/pneumonia.
BACT_DOWN = {'HLA-DRA': 1.0, 'CD74': 1.0, 'HLA-DPA1': 1.0, 'HLA-DMB': 1.0,
             'CCR7': 1.0, 'KLRB1': 0.5, 'CD3E': 0.5}

MODULES = [  # (genes, module weight in the score)
    (VIRAL_ISG, 1.0),
    (VIRAL_OTHER, 0.3),
    (BACT, -1.0),
    (BACT_DOWN, 0.3),
]


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    w = np.zeros(len(features))
    for genes, mw in MODULES:
        present = {g: v for g, v in genes.items() if g in idx}
        tot = sum(present.values())
        if tot == 0:
            continue
        for g, v in present.items():
            w[idx[g]] += mw * v / tot
    ci = {c: i for i, c in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)))
    W0[ci['viral']] = w / 2
    W0[ci['bacterial']] = -w / 2
    return {'W0': W0, 'b': np.zeros(len(classes))}
