import numpy as np

# Viral vs bacterial acute respiratory infection from whole-blood expression.
# Hand-set linear model: score = (weighted mean z of type-I interferon-stimulated genes
#   + viral-specific non-ISG markers) - (weighted mean z of bacterial / neutrophil
#   emergency-granulopoiesis and inflammation markers).

# Type I interferon-stimulated genes (strongly induced in blood by respiratory viruses,
# little by typical bacterial pneumonia).  weight = relative importance.
VIRAL = {
    "IFI27": 2.0,     # most viral-specific single ISG (Tang 2017, Sweeney 2016)
    "IFI44L": 2.0,    # Herberg 2016 2-gene signature
    "RSAD2": 1.5,
    "ISG15": 1.0,
    "IFI44": 1.5,
    "MX1": 1.0,
    "OAS1": 1.0,
    "OAS2": 1.0,
    "OAS3": 1.0,
    "OASL": 1.0,
    "IFIT1": 1.0,
    "IFIT2": 0.7,
    "IFIT3": 1.0,
    "IFIT5": 0.5,
    "HERC5": 1.0,
    "HERC6": 0.7,
    "SIGLEC1": 1.0,
    "IFI6": 1.0,
    "LY6E": 0.7,
    "XAF1": 0.7,
    "USP18": 0.7,
    "SERPING1": 1.0,
    "LAMP3": 0.7,
    "IRF7": 0.5,
    "DDX58": 0.5,
    "IFIH1": 0.5,
    "DDX60": 0.7,
    "SPATS2L": 0.5,
    "RTP4": 0.5,
    "SAMD9": 0.5,
    "PLSCR1": 0.5,
    "EIF2AK2": 0.5,
    "LGALS3BP": 0.5,
    "TRIM22": 0.3,
    "HESX1": 0.5,
    "ZBP1": 0.3,
    # non-ISG viral markers from the Sweeney 7-gene set
    "JUP": 0.5,
    "LAX1": 0.5,
}

# Up in bacterial infection: neutrophilia / left shift / emergency granulopoiesis,
# acute-phase and IL-1 axis, plus Sweeney's bacterial-up genes.
BACTERIAL = {
    "HK3": 1.0,
    "TNIP1": 0.7,
    "GPAA1": 0.5,
    "CTSB": 0.5,
    "CD177": 1.0,
    "MMP8": 1.0,
    "MMP9": 0.7,
    "LCN2": 0.7,
    "OLFM4": 0.7,
    "CEACAM8": 0.7,
    "ARG1": 0.7,
    "HP": 0.7,
    "IL1R2": 0.7,
    "ANXA3": 0.7,
    "S100A12": 0.7,
    "TCN1": 0.5,
    "ORM1": 0.5,
    "VNN1": 0.5,
    "IL1RN": 0.3,
    "SOCS3": 0.3,
}

VIRAL_SCALE = 1.0
BACT_SCALE = 1.0


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    n = len(features)
    w = np.zeros(n, dtype=np.float64)

    def add(genes, scale):
        present = {g: v for g, v in genes.items() if g in idx}
        tot = sum(present.values())
        if tot <= 0:
            return
        for g, v in present.items():
            w[idx[g]] += scale * v / tot

    add(VIRAL, VIRAL_SCALE)
    add(BACTERIAL, -BACT_SCALE)

    ci = {c: i for i, c in enumerate(classes)}
    W0 = np.zeros((len(classes), n), dtype=np.float64)
    W0[ci["viral"]] = 0.5 * w
    W0[ci["bacterial"]] = -0.5 * w
    b = np.zeros(len(classes), dtype=np.float64)
    return {"W0": W0, "b": b}
