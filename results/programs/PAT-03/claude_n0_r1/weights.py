import numpy as np

# Hand-set linear model: a Gaussian "naive Bayes" with one shared spread per feature.
# For every feature I write down the value I expect for a typical nucleus of each class
# (from H&E morphology at 40x) and a typical within-class spread. The log-likelihood
# ratio of a Gaussian with shared variance is linear in x:
#     logit_k += w * (mu_k / s^2) * x  -  w * mu_k^2 / (2 s^2)
# where w < 1 discounts features that repeat information from other features
# (size is measured four times, roundness three times, ...).
# Class priors are flattened (prior ** 0.5) because macro F1 rewards finding the
# rare neutrophils and macrophages more than plain accuracy does.

CLASSES = ["epithelial", "lymphocyte", "neutrophil", "macrophage"]

#                feature            epi     lym     neu     mac     spread  discount
TABLE = [
    ("area_um2",                   42.0,   20.0,   30.0,   40.0,   14.0,   0.55),
    ("perimeter_um",               24.5,   16.5,   21.5,   25.0,    5.0,   0.15),
    ("major_axis_um",               8.6,    5.8,    7.4,    8.8,    2.0,   0.15),
    ("minor_axis_um",               6.1,    4.4,    5.0,    6.2,    1.1,   0.45),
    ("eccentricity",                0.70,   0.55,   0.68,   0.70,   0.15,  0.50),
    ("solidity",                    0.956,  0.965,  0.930,  0.942,  0.020, 0.70),
    ("circularity",                 0.89,   0.935,  0.83,   0.865,  0.07,  0.35),
    ("h_od_mean",                   0.46,   0.66,   0.56,   0.37,   0.18,  0.60),
    ("h_od_sd",                     0.19,   0.17,   0.22,   0.17,   0.07,  0.30),
    ("e_od_mean",                   0.105,  0.100,  0.140,  0.135,  0.060, 0.50),
    ("h_od_gradient",               0.36,   0.48,   0.50,   0.33,   0.15,  0.30),
    ("dark_fraction",               0.48,   0.49,   0.44,   0.48,   0.12,  0.30),
    ("dark_blobs",                  1.20,   1.05,   1.70,   1.25,   0.50,  0.70),
    ("dark_contrast",               0.29,   0.30,   0.38,   0.27,   0.12,  0.40),
    ("ring_h_od_mean",              0.22,   0.24,   0.17,   0.13,   0.12,  0.50),
    ("ring_e_od_mean",              0.105,  0.090,  0.130,  0.130,  0.050, 0.50),
]

# Extra log-odds for the rarest class on top of the flattened prior: macrophages look
# like pale epithelial nuclei, so without a push they are almost never chosen and their
# F1 is zero, which costs a quarter of the macro F1.
EXTRA_BIAS = {"macrophage": 0.6}

TRAIN_COUNTS = {"epithelial": 10549, "lymphocyte": 10901, "neutrophil": 523, "macrophage": 405}
PRIOR_POWER = 0.5


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cdx = {c: i for i, c in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)))
    b = np.zeros(len(classes))

    order = [cdx[c] for c in CLASSES]
    for name, e, l, n, m, s, w in TABLE:
        j = idx[name]
        for k, mu in zip(order, (e, l, n, m)):
            W0[k, j] += w * mu / s ** 2
            b[k] -= w * mu ** 2 / (2 * s ** 2)

    total = sum(TRAIN_COUNTS.values())
    for c, cnt in TRAIN_COUNTS.items():
        b[cdx[c]] += PRIOR_POWER * np.log(cnt / total)
    for c, v in EXTRA_BIAS.items():
        b[cdx[c]] += v

    # Remove the common part (does not change the argmax, keeps numbers small).
    W0 -= W0.mean(axis=0, keepdims=True)
    b -= b.mean()
    return {"W0": W0, "b": b}
