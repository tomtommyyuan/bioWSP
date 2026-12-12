"""Hand-written nucleus-type classifier (no training).

Structure: a hand-specified naive-Bayes-like model. For each of several "axes" (one input feature,
optionally transformed, e.g. log of area) I write, from histology knowledge, a guessed class-conditional
distribution for each of the 4 classes. The per-class log-likelihood of each axis is evaluated at a few
knots and represented exactly as a clamped piecewise-linear function of the raw feature using ReLU
hinge units (hidden layer). The logits are the importance-weighted sum of those log-likelihoods plus a
partially applied log prior.
"""
import numpy as np

CLASSES = ["epithelial", "lymphocyte", "neutrophil", "macrophage"]

# Training class frequencies from TASK.md.
PRIOR = np.array([10549, 10901, 523, 405], dtype=float)
PRIOR_POWER = 0.3         # <1: shift decisions towards the rare classes (macro F1)
RARE_BOOST = np.array([0.0, 0.0, 0.5, 0.0])


def _gauss(mu, sd):
    return ("gauss", np.array(mu, float), np.array(sd, float))


# axis: feature, transform, knots (raw scale), class params, importance
AXES = [
    # size: lymphocytes small (~5 um round), epithelial and macrophage nuclei larger
    dict(f="area_um2", t="log", knots=[8, 13, 18, 25, 35, 50, 75, 110],
         p=_gauss([np.log(40), np.log(19), np.log(38), np.log(65)], [0.45, 0.30, 0.40, 0.50]), w=1.0),
    # shape
    dict(f="eccentricity", t="id", knots=[0.3, 0.5, 0.7, 0.9],
         p=_gauss([0.72, 0.55, 0.62, 0.70], [0.14, 0.16, 0.16, 0.15]), w=0.8),
    dict(f="solidity", t="id", knots=[0.88, 0.92, 0.95, 0.98],
         p=_gauss([0.955, 0.965, 0.925, 0.94], [0.018, 0.013, 0.03, 0.025]), w=0.8),
    dict(f="circularity", t="id", knots=[0.65, 0.8, 0.9, 1.0],
         p=_gauss([0.87, 0.92, 0.82, 0.85], [0.07, 0.05, 0.09, 0.08]), w=0.4),
    # staining inside the nucleus: lymphocytes dense dark chromatin, epithelium/macrophage paler
    dict(f="h_od_mean", t="id", knots=[0.15, 0.35, 0.5, 0.7, 1.1],
         p=_gauss([0.45, 0.65, 0.55, 0.38], [0.16, 0.18, 0.18, 0.15]), w=0.7),
    dict(f="h_od_sd", t="id", knots=[0.06, 0.15, 0.25, 0.43],
         p=_gauss([0.19, 0.20, 0.24, 0.17], [0.07, 0.07, 0.07, 0.07]), w=0.3),
    dict(f="e_od_mean", t="id", knots=[-0.05, 0.05, 0.12, 0.25],
         p=_gauss([0.10, 0.10, 0.15, 0.15], [0.06, 0.06, 0.06, 0.06]), w=0.7),
    dict(f="h_od_gradient", t="id", knots=[0.14, 0.3, 0.5, 0.95],
         p=_gauss([0.38, 0.50, 0.50, 0.35], [0.15, 0.18, 0.18, 0.14]), w=0.5),
    # dark part: neutrophil lobes = several dark blobs, high contrast, low dark fraction
    dict(f="dark_fraction", t="id", knots=[0.18, 0.4, 0.55, 0.83],
         p=_gauss([0.48, 0.52, 0.40, 0.42], [0.12, 0.12, 0.12, 0.12]), w=0.5),
    dict(f="dark_blobs", t="cat", knots=[1, 2, 3],
         p=("cat", np.array([[0.75, 0.20, 0.05],
                             [0.88, 0.10, 0.02],
                             [0.40, 0.40, 0.20],
                             [0.70, 0.23, 0.07]])), w=0.8),
    dict(f="dark_contrast", t="id", knots=[0.1, 0.25, 0.4, 0.8],
         p=_gauss([0.30, 0.30, 0.42, 0.34], [0.12, 0.12, 0.15, 0.12]), w=0.5),
    # surroundings
    dict(f="ring_h_od_mean", t="id", knots=[0.01, 0.12, 0.25, 0.64],
         p=_gauss([0.18, 0.26, 0.22, 0.18], [0.10, 0.12, 0.12, 0.10]), w=0.4),
    dict(f="ring_e_od_mean", t="id", knots=[0.0, 0.08, 0.15, 0.26],
         p=_gauss([0.11, 0.08, 0.11, 0.11], [0.06, 0.06, 0.06, 0.06]), w=0.4),
]


def _loglik(ax, k):
    """Per-class log-likelihood at knot values k -> array (4, len(k))."""
    kind = ax["p"][0]
    if kind == "cat":
        return np.log(ax["p"][1])
    mu, sd = ax["p"][1], ax["p"][2]
    v = np.log(k) if ax["t"] == "log" else np.asarray(k, float)
    return -0.5 * ((v[None, :] - mu[:, None]) / sd[:, None]) ** 2 - np.log(sd)[:, None]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = [classes.index(c) for c in CLASSES]
    nf, nc = len(features), len(classes)
    W1, b1, W2 = [], [], []
    b = np.zeros(nc)
    for ax in AXES:
        k = np.asarray(ax["knots"], float)
        L = _loglik(ax, k) * ax["w"]           # (4, m)
        L = L - L.mean(axis=0, keepdims=True)  # only differences between classes matter
        slopes = np.diff(L, axis=1) / np.diff(k)[None, :]   # (4, m-1)
        # f(v) = L[:,0] + sum_j slopes_j * (relu(v-k_j) - relu(v-k_{j+1}))  (clamped outside)
        coef = np.zeros((4, len(k)))
        coef[:, :-1] += slopes
        coef[:, 1:] -= slopes
        for j, kj in enumerate(k):
            row = np.zeros(nf)
            row[idx[ax["f"]]] = 1.0
            W1.append(row)
            b1.append(-kj)
            col = np.zeros(nc)
            col[cidx] = coef[:, j]
            W2.append(col)
        b[cidx] += L[:, 0]
    logp = np.log(PRIOR / PRIOR.sum())
    b[cidx] += PRIOR_POWER * logp + RARE_BOOST
    W1 = np.array(W1)
    assert W1.shape[0] <= 64, W1.shape
    return dict(W0=np.zeros((nc, nf)), b=b, W1=W1, b1=np.array(b1), W2=np.array(W2).T)
