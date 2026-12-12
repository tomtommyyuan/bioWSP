import numpy as np

# Hand-written prototype (shared-diagonal-Gaussian / LDA-style) classifier.
# Each class has an expected asinh(v/5) level for each informative marker (from
# knowledge of haematopoietic surface phenotypes). With one shared noise sd per
# marker, the Gaussian log-likelihood is linear in x:
#   logit_c = sum_m (mu_cm * x_m - mu_cm^2 / 2) / sd_m^2 + log-prior_c
# Inputs are first clipped to [0, cap_m] through the hidden layer
# (clip(x) = relu(x) - relu(x - cap)) so that a single extremely bright or
# noisy marker cannot dominate the decision.

CLASSES = [
    "CD34+CD38lo_HSCs", "CD34+CD38+CD123-_HSPCs", "CD34+CD38+CD123+_HSPCs",
    "Pro_B_cells", "Pre_B_cells", "Mature_B_cells", "Plasma_B_cells",
    "CD4_T_cells", "CD8_T_cells", "CD16-_NK_cells", "CD16+_NK_cells",
    "pDCs", "Monocytes", "Basophils",
]

# columns: HSC, HSPC123-, HSPC123+, ProB, PreB, MatB, Plasma, CD4T, CD8T, NK16-, NK16+, pDC, Mono, Baso
PROTO = {
    #           HSC  P-   P+   ProB PreB MatB Plas CD4  CD8  NK-  NK+  pDC  Mono Baso
    "CD45RA": [0.8, 1.2, 2.5, 2.0, 2.5, 4.0, 1.0, 2.5, 3.0, 3.5, 4.0, 3.5, 1.0, 0.5],
    "CD133":  [3.0, 2.0, 2.0, 1.0, 0.3, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.3, 0.2, 0.3],
    "CD19":   [0.3, 0.3, 0.3, 3.0, 3.5, 3.5, 1.5, 0.2, 0.2, 0.2, 0.2, 0.3, 0.2, 0.2],
    "CD22":   [0.3, 0.3, 0.5, 1.5, 2.5, 3.5, 0.5, 0.2, 0.2, 0.3, 0.3, 0.5, 0.5, 0.5],
    "CD11b":  [0.3, 0.5, 0.5, 0.2, 0.2, 0.3, 0.3, 0.3, 0.8, 1.0, 3.0, 0.3, 4.0, 2.5],
    "CD4":    [0.3, 0.3, 0.5, 0.2, 0.2, 0.3, 0.3, 4.0, 0.3, 0.3, 0.3, 2.5, 2.5, 0.8],
    "CD8":    [0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.3, 4.5, 1.0, 1.5, 0.2, 0.3, 0.2],
    "CD34":   [4.5, 4.5, 4.5, 3.5, 0.3, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.3, 0.2, 0.3],
    "Flt3":   [1.5, 1.5, 2.5, 1.0, 0.5, 0.5, 0.3, 0.2, 0.2, 0.3, 0.3, 1.5, 1.5, 0.3],
    "CD20":   [0.2, 0.2, 0.2, 0.3, 0.8, 4.5, 0.3, 0.3, 0.5, 0.2, 0.2, 0.3, 0.2, 0.2],
    "CXCR4":  [2.0, 2.0, 2.0, 3.5, 3.5, 2.5, 3.0, 2.5, 2.5, 2.0, 1.5, 3.0, 2.0, 3.0],
    "CD45":   [4.0, 4.0, 4.2, 3.8, 4.3, 5.2, 3.5, 5.5, 5.5, 5.0, 5.2, 4.8, 5.0, 4.5],
    "CD123":  [1.0, 0.8, 3.0, 0.5, 0.3, 0.5, 0.3, 0.3, 0.3, 0.5, 0.5, 4.5, 1.5, 4.5],
    "CD14":   [0.2, 0.2, 0.3, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 4.0, 0.3],
    "CD33":   [2.0, 2.5, 3.0, 0.3, 0.2, 0.2, 0.3, 0.2, 0.2, 0.5, 0.5, 1.0, 4.5, 2.5],
    "CD11c":  [0.3, 0.3, 0.5, 0.2, 0.2, 1.0, 0.3, 0.3, 0.5, 1.5, 2.5, 0.5, 4.0, 1.5],
    "CD7":    [0.8, 0.5, 0.5, 0.3, 0.2, 0.2, 0.2, 3.5, 3.5, 4.0, 3.5, 1.0, 0.3, 0.3],
    "CD16":   [0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.4, 0.5, 4.0, 0.2, 0.8, 0.3],
    "CD38":   [1.5, 3.8, 3.8, 4.5, 4.5, 2.0, 5.5, 1.5, 1.8, 3.5, 3.5, 3.5, 2.5, 3.0],
    "CD13":   [2.0, 2.5, 3.0, 0.3, 0.2, 0.2, 0.3, 0.2, 0.2, 0.3, 0.3, 0.3, 4.0, 2.0],
    "CD3":    [0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 4.5, 4.5, 0.3, 0.3, 0.2, 0.2, 0.2],
    "CD117":  [2.5, 3.0, 3.0, 0.5, 0.3, 0.2, 0.5, 0.2, 0.2, 0.3, 0.3, 0.3, 0.3, 0.5],
    "HLA-DR": [3.5, 4.0, 4.5, 4.5, 4.5, 5.0, 2.5, 0.8, 1.2, 0.8, 0.8, 4.8, 4.5, 0.3],
    "CD64":   [0.3, 0.3, 0.8, 0.2, 0.2, 0.2, 0.3, 0.2, 0.2, 0.2, 0.2, 0.3, 3.5, 0.3],
}

# shared per-marker noise sd (asinh units); larger = less trusted
SD = {
    "CD45RA": 0.9, "CD133": 0.9, "CD19": 0.7, "CD22": 0.9, "CD11b": 0.9,
    "CD4": 0.8, "CD8": 0.7, "CD34": 0.7, "Flt3": 1.1, "CD20": 0.7,
    "CXCR4": 1.3, "CD45": 0.9, "CD123": 0.8, "CD14": 0.8, "CD33": 0.8,
    "CD11c": 0.9, "CD7": 0.8, "CD16": 0.7, "CD38": 0.8, "CD13": 0.9,
    "CD3": 0.7, "CD117": 0.9, "HLA-DR": 0.8, "CD64": 0.9,
}

COUNTS = {
    "CD34+CD38lo_HSCs": 250, "CD34+CD38+CD123-_HSPCs": 1229, "CD34+CD38+CD123+_HSPCs": 122,
    "Pro_B_cells": 310, "Pre_B_cells": 2783, "Mature_B_cells": 4200, "Plasma_B_cells": 87,
    "CD4_T_cells": 8235, "CD8_T_cells": 6903, "CD16-_NK_cells": 1303, "CD16+_NK_cells": 470,
    "pDCs": 580, "Monocytes": 4988, "Basophils": 261,
}
PRIOR_STRENGTH = 0.5  # partial log-prior: helps precision of rare classes without starving them


def build(features, classes):
    F, C = len(features), len(classes)
    fidx = {m: i for i, m in enumerate(features)}
    cidx = [CLASSES.index(c) for c in classes]

    W0 = np.zeros((C, F))
    b = np.zeros(C)
    W1 = np.zeros((64, F))
    b1 = np.zeros(64)
    W2 = np.zeros((C, 64))

    # hidden units: for marker j (j < 32), unit 2j = relu(x), unit 2j+1 = relu(x - cap)
    for m, mus in PROTO.items():
        j = fidx[m]
        mu = np.array(mus)[cidx]
        cap = mu.max() + 0.7
        prec = 1.0 / SD[m] ** 2
        W1[2 * j, j] = 1.0
        W1[2 * j + 1, j] = 1.0
        b1[2 * j + 1] = -cap
        w = mu * prec
        W2[:, 2 * j] = w
        W2[:, 2 * j + 1] = -w
        b += -0.5 * mu ** 2 * prec

    cnt = np.array([COUNTS[c] for c in classes], dtype=float)
    b += PRIOR_STRENGTH * np.log(cnt / cnt.mean())

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
