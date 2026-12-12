import numpy as np

# Hand-set linear model: viral-vs-bacterial score from whole-blood expression.
#   score = (weighted mean z of interferon-stimulated genes, up in viral infection)
#         - (weighted mean z of neutrophil-activation / bacterial-response genes)
#         + (small term for lymphocyte genes, depressed in bacterial pneumonia/sepsis)
# A purely linear model is used on purpose: the per-gene batch offset that remains in
# the test batch then only adds a constant to every score and does not change the ranking.

# Type I interferon-stimulated genes (viral up).  Weight reflects how specific/strong.
VIRAL = {
    'IFI27': 2.0, 'IFI44L': 2.0, 'RSAD2': 2.0, 'ISG15': 1.5, 'IFI44': 1.5,
    'IFIT1': 1.5, 'IFIT3': 1.5, 'IFIT2': 1.0, 'IFIT5': 0.5, 'MX1': 1.5,
    'MX2': 1.0, 'OAS1': 1.5, 'OAS2': 1.0, 'OAS3': 1.5, 'OASL': 1.0,
    'HERC5': 1.5, 'HERC6': 1.0, 'SIGLEC1': 1.5, 'LY6E': 1.0, 'IFI6': 1.5,
    'SERPING1': 1.0, 'USP18': 1.0, 'XAF1': 1.0, 'LAMP3': 1.0, 'SPATS2L': 0.5,
    'DDX58': 1.0, 'DDX60': 1.0, 'RTP4': 1.0, 'EIF2AK2': 0.5, 'IFI35': 0.5,
    'TRIM22': 0.5, 'LGALS3BP': 0.5, 'OTOF': 1.0, 'HESX1': 0.5, 'SAMD9': 0.5,
    'ZBP1': 0.5, 'STAT1': 0.5, 'PLSCR1': 0.5, 'SP110': 0.5, 'BST2': 0.5,
    # Sweeney et al. 2016 bacterial/viral signature, viral-side genes
    'JUP': 1.0, 'LAX1': 1.0,
}

# Bacterial infection: emergency granulopoiesis / neutrophil activation and
# Sweeney et al. bacterial-side genes (HK3, TNIP1, GPAA1, CTSB).
BACTERIAL = {
    'HP': 1.5, 'LCN2': 1.5, 'CEACAM8': 1.5, 'MMP8': 1.5, 'OLFM4': 1.0,
    'CD177': 1.5, 'ARG1': 1.0, 'LTF': 1.0, 'ANXA3': 1.5, 'IL1R2': 1.5,
    'TNFAIP6': 1.0, 'S100A12': 1.0, 'PGLYRP1': 1.0, 'MMP9': 1.0, 'ORM1': 1.0,
    'TCN1': 1.0, 'VNN1': 1.0, 'IRAK3': 1.0, 'GYG1': 0.5, 'KCNJ15': 1.0,
    'OPLAH': 1.0, 'IL18R1': 1.0, 'GRB10': 0.5, 'CEACAM1': 0.5, 'DEFA4': 0.5,
    'ELANE': 0.5, 'CAMP': 0.5, 'ALPL': 0.5, 'SOCS3': 0.5, 'CD163': 0.5,
    'FKBP5': 0.5, 'SIGLEC5': 0.5, 'CYP19A1': 0.5, 'ECHDC3': 0.5,
    'HK3': 1.5, 'TNIP1': 1.0, 'GPAA1': 1.0, 'CTSB': 1.0,
}

# Lymphocyte genes: relatively preserved in (mild) viral illness, lymphopenia in bacterial.
LYMPH = {
    'CD3E': 1.0, 'CD3D': 1.0, 'CD3G': 1.0, 'CD247': 0.5, 'CD2': 0.5, 'CD5': 0.5,
    'CD6': 0.5, 'LCK': 0.5, 'CCR7': 1.0, 'IL7R': 1.0, 'CD28': 0.5, 'TCF7': 0.5,
    'LEF1': 0.5, 'MAL': 0.5, 'CD79A': 0.5, 'MS4A1': 0.5, 'FCER2': 0.5,
    'KLRB1': 0.5, 'HLA-DRA': 0.5, 'CD74': 0.5,
}

GROUP_WEIGHT = {'viral': 1.0, 'bacterial': 1.0, 'lymph': 0.3}


def _add(w, idx, genes, total, sign):
    present = {g: v for g, v in genes.items() if g in idx}
    s = sum(present.values())
    if s == 0:
        return
    for g, v in present.items():
        w[idx[g]] += sign * total * v / s


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    n = len(features)
    w = np.zeros(n)
    _add(w, idx, VIRAL, GROUP_WEIGHT['viral'], +1.0)
    _add(w, idx, BACTERIAL, GROUP_WEIGHT['bacterial'], -1.0)
    _add(w, idx, LYMPH, GROUP_WEIGHT['lymph'], +1.0)

    ci = {c: i for i, c in enumerate(classes)}
    W0 = np.zeros((2, n))
    W0[ci['viral']] = 0.5 * w
    W0[ci['bacterial']] = -0.5 * w
    b = np.zeros(2)
    return {'W0': W0, 'b': b}
