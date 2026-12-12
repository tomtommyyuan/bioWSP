import numpy as np

# Hand-set linear model: score = viral-vs-bacterial host-response index built from
# gene modules (each module = weighted mean of standardised gene values).

# Type I interferon-stimulated genes (strongly induced in blood by acute viral infection).
# IFN-gamma-dominant genes (GBP1, STAT1, CXCL10, FCGR1A) are left out: they also rise in bacterial infection.
IFN_CORE = ["IFI27", "IFI44L", "RSAD2", "ISG15", "IFIT1", "IFI44", "HERC5", "OAS3", "MX1",
            "SIGLEC1", "IFI6", "EPSTI1", "LY6E", "OASL", "USP18", "IFIT3", "OAS1", "OAS2"]
IFN_OTHER = ["MX2", "IFIT2", "IFIT5", "HERC6", "XAF1", "IFI35", "IRF7", "LAMP3", "DDX58",
             "IFIH1", "SPATS2L", "RTP4", "PLSCR1", "SAMD9", "DDX60", "TRIM22", "EIF2AK2",
             "BST2", "SP110", "PARP12", "ZBP1", "CMPK2", "SAMD9L", "PARP9"]
IFN_EXTRA = {"IFI27": 2.0, "IFI44L": 2.0, "RSAD2": 1.5, "ISG15": 1.5}

# Neutrophil activation / emergency granulopoiesis / acute-phase genes (bacterial infection, sepsis).
NEUT = ["LCN2", "LTF", "MMP8", "CEACAM8", "OLFM4", "CD177", "ARG1", "ANXA3", "S100A12",
        "MMP9", "IL1R2", "TLR5", "HP", "ORM1", "ALPL", "KCNJ15", "PFKFB3", "DEFA4", "CAMP",
        "TNFAIP6", "SOCS3", "SLC2A3", "C3AR1", "CD163", "IL18R1", "CYP1B1", "HPGD"]

# Sweeney et al. 2016 bacterial-vs-viral genes.
SW_BACT = ["HK3", "TNIP1", "GPAA1", "CTSB"]   # higher in bacterial
SW_VIR = ["JUP", "LAX1"]                       # higher in viral (with IFI27, already above)
FAM89A = ["FAM89A"]                            # Herberg 2-gene: higher in bacterial

# Lymphocytes: relatively preserved in (mild) viral illness, depressed in bacterial sepsis/pneumonia.
LYMPH = ["CD3E", "CD247", "LCK", "CCR7", "IL7R", "MS4A1", "CD79A", "KLRB1", "GZMK", "FCER1A"]

MODULE_WEIGHTS = [
    # (genes, per-gene relative weights or None, module weight)
    ("ifn", +1.00),
    ("neut", -0.60),
    ("sw_bact", -0.35),
    ("fam89a", -0.20),
    ("sw_vir", +0.25),
    ("lymph", +0.20),
]


def _module(name):
    if name == "ifn":
        g = {x: 1.0 for x in IFN_OTHER}
        g.update({x: 1.5 for x in IFN_CORE})
        g.update(IFN_EXTRA)
        return g
    lists = {"neut": NEUT, "sw_bact": SW_BACT, "fam89a": FAM89A, "sw_vir": SW_VIR, "lymph": LYMPH}
    return {x: 1.0 for x in lists[name]}


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    n = len(features)
    w = np.zeros(n, dtype=np.float64)
    for name, mw in MODULE_WEIGHTS:
        genes = {g: v for g, v in _module(name).items() if g in idx}
        if not genes:
            continue
        tot = sum(genes.values())
        for g, v in genes.items():
            w[idx[g]] += mw * v / tot   # module = weighted mean of z-scores

    ci = {c: i for i, c in enumerate(classes)}
    W0 = np.zeros((len(classes), n), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    W0[ci["viral"]] = 0.5 * w
    W0[ci["bacterial"]] = -0.5 * w
    # small prior offset toward the training majority class (viral); does not affect ranking
    b[ci["viral"]] = 0.05
    b[ci["bacterial"]] = -0.05
    return {"W0": W0, "b": b}
