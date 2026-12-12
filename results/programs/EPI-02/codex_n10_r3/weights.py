"""Hand-specified blood smoking score; no parameter estimation."""

import numpy as np


# CpG, presumed never-smoker beta, typical smoking-associated decrease,
# and relative biological evidence weight. These are deliberately rounded
# biological assumptions, not estimates from individual-level data.
CORE = (
    ("cg05575921", 0.85, 0.15, 0.40),  # AHRR: principal exposure marker
    ("cg03636183", 0.73, 0.10, 0.18),  # F2RL3
    ("cg21566642", 0.51, 0.10, 0.14),  # 2q37 / ALPPL2 region
    ("cg06126421", 0.83, 0.15, 0.15),  # 6p21 smoking locus
    ("cg19859270", 0.94, 0.04, 0.08),  # GPR15
    ("cg09935388", 0.87, 0.12, 0.05),  # GFI1
)


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    current = classes.index("current_smoker")
    never = classes.index("never_smoker")
    coefficients = np.zeros(len(features), dtype=np.float64)
    intercept = -0.35
    for site, reference, decrease, importance in CORE:
        coefficients[idx[site]] -= importance / decrease
        intercept += importance * reference / decrease
    w0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    w0[current] = coefficients / 2.0
    w0[never] = -coefficients / 2.0
    b[current] = intercept / 2.0
    b[never] = -intercept / 2.0
    return {"W0": w0, "b": b}
