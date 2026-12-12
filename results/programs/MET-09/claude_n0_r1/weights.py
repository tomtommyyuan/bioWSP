import numpy as np

# Hand-set linear model: score = sum_i w_i * x_i + c.
# Signs come from prior knowledge of serum metabolomics in gastric cancer
# (purine salvage / polyamine pathway, eicosanoid inflammation, sphingolipid
# signalling and gut-microbial co-metabolites up; NAD precursors and
# dicarboxylic acids down). Magnitudes are deliberately modest and spread
# across features, since no single sign is certain and the test cohort is
# external.
WEIGHTS = {
    "Taurine": 0.15,
    "Azelaic acid": -0.30,
    "Phenylacetylglutamine": 0.25,
    "Traumatic acid": -0.10,
    "9,12,13-TODEA": 0.20,
    "12-HETE": 0.35,
    "Monoethylhexyl phthalic acid": 0.15,
    "Hypoxanthine": 0.45,
    "Sphingosine": 0.30,
    "5'-Methylthioadenosine": 0.40,
    "Glycyl-Phenylalanine": 0.15,
    "Niacinamide": -0.35,
}

# Standardized training medians quoted in TASK.md (used only to centre the
# score so that a "typical" participant sits near the decision threshold).
MEDIANS = {
    "Taurine": -0.31,
    "Azelaic acid": 0.22,
    "Phenylacetylglutamine": 0.09,
    "Traumatic acid": -0.08,
    "9,12,13-TODEA": -0.43,
    "12-HETE": -0.45,
    "Monoethylhexyl phthalic acid": -0.24,
    "Hypoxanthine": -0.05,
    "Sphingosine": -0.32,
    "5'-Methylthioadenosine": 0.10,
    "Glycyl-Phenylalanine": -0.52,
    "Niacinamide": -0.17,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("early_gastric_cancer")
    neg = 1 - pos
    w = np.zeros(len(features))
    c = 0.0
    for name, wt in WEIGHTS.items():
        w[idx[name]] = wt
        c -= wt * MEDIANS[name]
    W0 = np.zeros((2, len(features)))
    W0[pos] = w / 2.0
    W0[neg] = -w / 2.0
    b = np.array([0.0, 0.0])
    b[pos] = c / 2.0
    b[neg] = -c / 2.0
    return {"W0": W0, "b": b}
