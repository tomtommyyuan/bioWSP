import numpy as np

# Hand-set per-metabolite direction/strength (positive = higher in early gastric
# cancer than in the pooled benign / advanced-cancer / healthy groups).
# Inputs are standardized log1p concentrations, so weights are on a common scale.
# Main signal: lipid oxidation products. Oxylipins / sphingoid base (12-HETE,
# 9,12,13-TODEA, sphingosine) score lower, and the dicarboxylic acids (azelaic,
# traumatic) score higher, in early cancer. The other metabolites get small weights.
PRIOR = {
    "Taurine": 0.2,
    "Azelaic acid": 0.6,
    "Phenylacetylglutamine": 0.15,
    "Traumatic acid": 0.4,
    "9,12,13-TODEA": -0.8,
    "12-HETE": -0.8,
    "Monoethylhexyl phthalic acid": 0.0,   # environmental contaminant: no weight
    "Hypoxanthine": -0.3,
    "Sphingosine": -0.6,
    "5'-Methylthioadenosine": -0.3,
    "Glycyl-Phenylalanine": 0.15,
    "Niacinamide": -0.25,
}

CLIP = 2.5  # each input's contribution is capped at |x| = 2.5 SD (outlier robustness)


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("early_gastric_cancer")
    neg = 1 - pos
    n = len(features)
    w = np.zeros(n)
    for name, v in PRIOR.items():
        w[idx[name]] = v

    # Linear part: score = w @ x  (split symmetrically across the two logits)
    W0 = np.zeros((2, n))
    W0[pos] = w / 2.0
    W0[neg] = -w / 2.0
    b = np.zeros(2)

    # clip(x, -c, c) = x - relu(x - c) + relu(-x - c); hidden layer supplies the
    # two correction terms per input.
    H = 2 * n
    W1 = np.zeros((H, n))
    b1 = np.full(H, -CLIP)
    W2 = np.zeros((2, H))
    for i in range(n):
        W1[2 * i, i] = 1.0       # relu(x - c)
        W1[2 * i + 1, i] = -1.0  # relu(-x - c)
        W2[pos, 2 * i] = -w[i] / 2.0
        W2[neg, 2 * i] = w[i] / 2.0
        W2[pos, 2 * i + 1] = w[i] / 2.0
        W2[neg, 2 * i + 1] = -w[i] / 2.0
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
