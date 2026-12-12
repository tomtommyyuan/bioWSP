import numpy as np

# Hand-set prior directions (positive = higher in early gastric cancer serum).
# Magnitudes reflect confidence in the literature-based direction, not fitted values.
PRIOR = {
    "5'-Methylthioadenosine": +0.5,        # MTAP/polyamine pathway; tumour-derived, raised in cancer serum
    "Niacinamide": -0.5,                   # NAD+ precursor consumed by tumours; lower in cancer
    "12-HETE": +0.4,                       # pro-tumour / inflammatory eicosanoid (12-LOX)
    "Hypoxanthine": +0.4,                  # purine turnover / hypoxia, raised in cancer
    "Azelaic acid": -0.4,                  # dicarboxylic acid, reported lower in cancer patients
    "Sphingosine": +0.3,                   # sphingolipid remodelling in GC
    "Phenylacetylglutamine": +0.3,         # gut-microbial co-metabolite, raised with age / dysbiosis
    "Traumatic acid": -0.3,                # plant-derived oxylipin, diet/health marker
    "9,12,13-TODEA": -0.2,                 # linoleate-derived trihydroxy oxylipin
    "Taurine": +0.2,                       # taurine metabolism up in GC (weak prior)
    "Monoethylhexyl phthalic acid": +0.2,  # exogenous; weak, hospital-exposure prior
    "Glycyl-Phenylalanine": +0.2,          # dipeptide, protein catabolism (weak prior)
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("early_gastric_cancer")
    neg = 1 - pos
    w = np.zeros(len(features))
    for name, v in PRIOR.items():
        w[idx[name]] = v
    W0 = np.zeros((2, len(features)))
    W0[pos] = w / 2.0
    W0[neg] = -w / 2.0
    b = np.zeros(2)
    return {"W0": W0, "b": b}
