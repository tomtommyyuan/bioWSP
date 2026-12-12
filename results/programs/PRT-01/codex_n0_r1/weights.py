"""Hand-specified peptide retention model; no learned parameters or file I/O."""

import numpy as np


# C18 retention contributions in a hydrophobic-retention score. These are
# chemistry priors in the style of additive reversed-phase retention scales,
# not Kyte-Doolittle hydropathy and not parameters fitted to this task.
# C denotes carbamidomethylated cysteine. At acidic mobile-phase pH, D/E
# are mostly neutral, whereas K/R/H incur a substantial charge penalty.
RESIDUE = {
    "A": 1.10, "C": 0.50, "D": -0.30, "E": 0.30,
    "F": 10.50, "G": -0.20, "H": -3.00, "I": 6.80,
    "K": -3.20, "L": 9.60, "M": 5.80, "N": -0.80,
    "P": 2.10, "Q": -0.90, "R": -3.40, "S": -0.60,
    "T": -0.10, "V": 4.50, "W": 11.50, "Y": 4.20,
}

# Corrections to the contribution already counted above. The charged
# N terminus particularly attenuates a neighboring hydrophobic side chain.
N_TERMINAL = {
    "A": -0.60, "C": -0.20, "D": -0.20, "E": -0.50,
    "F": -3.00, "G": 0.30, "H": 0.10, "I": -1.80,
    "K": 0.50, "L": -2.20, "M": -1.80, "N": -0.10,
    "P": -0.60, "Q": -0.20, "R": 0.50, "S": 0.20,
    "T": 0.10, "V": -1.50, "W": -2.00, "Y": -1.00,
}

# A terminal basic residue has a smaller penalty than an internal one.
# Other C-terminal effects are deliberately small at this acidic pH.
C_TERMINAL = {
    "A": 0.00, "C": 0.00, "D": -0.10, "E": -0.10,
    "F": -0.60, "G": 0.00, "H": 0.30, "I": -0.40,
    "K": 0.80, "L": -0.50, "M": -0.30, "N": 0.00,
    "P": 0.00, "Q": 0.00, "R": 1.10, "S": 0.00,
    "T": 0.00, "V": -0.30, "W": -0.60, "Y": -0.30,
}

# (score threshold, change in slope). The cumulative slopes are
# 0, 1.10, 0.80, 0.68, 0.52, 0.30, 0. A score of 25 maps to 33 minutes
# before the long-peptide correction; very hydrophobic peptides approach
# the end of the run. This is a hand-chosen minutes mapping, not iRT.
RETENTION_HINGES = (
    (0.0, 1.10),
    (15.0, -0.30),
    (30.0, -0.12),
    (45.0, -0.16),
    (60.0, -0.22),
    (85.0, -0.30),
)


def build(features, classes):
    """Return float64 weights for W0 @ x + b + W2 @ relu(W1 @ x + b1)."""
    if len(features) != 66 or len(set(features)) != 66:
        raise ValueError("Expected 66 distinct peptide features")
    if len(classes) != 1:
        raise ValueError("Expected one retention-time target")

    idx = {name: i for i, name in enumerate(features)}
    expected = {"length", "mass", "kd_sum", "n_basic", "n_acidic", "n_aromatic"}
    expected.update(prefix + aa for prefix in ("n_", "nterm_", "cterm_")
                    for aa in RESIDUE)
    if set(features) != expected:
        raise ValueError("Unexpected peptide feature names")

    score = np.zeros(len(features), dtype=np.float64)
    for aa in RESIDUE:
        score[idx["n_" + aa]] = RESIDUE[aa]
        score[idx["nterm_" + aa]] = N_TERMINAL[aa]
        score[idx["cterm_" + aa]] = C_TERMINAL[aa]

    # Counts already encode composition and size. Mass, KD hydropathy and
    # aggregate counts are redundant and receive zero coefficients.
    width = len(RETENTION_HINGES) + 2
    W1 = np.zeros((width, len(features)), dtype=np.float64)
    b1 = np.zeros(width, dtype=np.float64)
    W2 = np.zeros((1, width), dtype=np.float64)
    for j, (threshold, slope_change) in enumerate(RETENTION_HINGES):
        W1[j] = score
        b1[j] = -threshold
        W2[0, j] = slope_change

    # Long peptides do not expose every residue independently to C18.
    # Apply a conservative discount of 0.35 min per residue above 20,
    # stopping at 30 residues to avoid excessive extrapolation.
    W1[-2, idx["length"]] = 1.0
    W1[-1, idx["length"]] = 1.0
    b1[-2:] = (-20.0, -30.0)
    W2[0, -2:] = (-0.35, 0.35)

    return {
        "W0": np.zeros((1, len(features)), dtype=np.float64),
        "b": np.array([8.5], dtype=np.float64),
        "W1": W1,
        "b1": b1,
        "W2": W2,
    }
