import numpy as np

# All 12 panel metabolites are treated as LOWER in early gastric cancer than in the pooled
# "other" groups (benign disease, advanced cancer, healthy).  Positive weight = pushes toward EGC.
LINEAR = {
    "Taurine": -0.4,
    "Azelaic acid": -0.8,
    "Phenylacetylglutamine": -0.4,
    "Traumatic acid": -0.8,
    "9,12,13-TODEA": -0.4,
    "12-HETE": -0.4,
    "Monoethylhexyl phthalic acid": -0.4,
    "Hypoxanthine": -0.4,
    "Sphingosine": -0.4,
    "5'-Methylthioadenosine": -0.4,
    "Glycyl-Phenylalanine": -0.4,
    "Niacinamide": -0.8,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("early_gastric_cancer")
    n = len(features)
    w = np.zeros(n)
    for name, v in LINEAR.items():
        w[idx[name]] = v
    W0 = np.zeros((2, n))
    W0[pos] = w / 2.0
    W0[1 - pos] = -w / 2.0
    b = np.zeros(2)
    return {"W0": W0, "b": b}
