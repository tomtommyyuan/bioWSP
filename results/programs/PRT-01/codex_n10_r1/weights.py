"""Hand-written C18 peptide retention model; no training or data access."""

import numpy as np


# Approximate residue retention coefficients from the SSRCalc C18 scale.
# C is the polar, carbamidomethylated form used in this task.
RESIDUE = {
    "A": 1.10, "C": 0.45, "D": 0.15, "E": 0.95,
    "F": 10.90, "G": -0.35, "H": -1.45, "I": 8.00,
    "K": -2.05, "L": 9.30, "M": 6.20, "N": -0.85,
    "P": 2.10, "Q": -0.40, "R": -1.40, "S": -0.15,
    "T": 0.65, "V": 5.00, "W": 12.25, "Y": 4.85,
}

# Approximate terminal coefficients on the same scale. The terminal amine
# screens a hydrophobic side chain; polar/basic residues need distinct values.
NTERM = {
    "A": 0.35, "C": 0.90, "D": 0.50, "E": 1.00,
    "F": 7.50, "G": 0.20, "H": -0.10, "I": 5.20,
    "K": -0.60, "L": 5.55, "M": 4.40, "N": 0.20,
    "P": 2.10, "Q": -0.70, "R": 0.50, "S": 0.80,
    "T": 0.80, "V": 2.90, "W": 11.10, "Y": 3.70,
}
CTERM = {
    "A": 0.80, "C": -0.50, "D": -0.50, "E": 0.00,
    "F": 10.50, "G": -0.90, "H": -1.30, "I": 8.40,
    "K": -1.90, "L": 9.60, "M": 5.80, "N": -1.20,
    "P": 0.20, "Q": -0.90, "R": -1.30, "S": -0.80,
    "T": 0.40, "V": 5.00, "W": 11.00, "Y": 4.00,
}


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    score = np.zeros(len(features), dtype=np.float64)
    for aa, value in RESIDUE.items():
        score[idx["n_" + aa]] = value
        score[idx["nterm_" + aa]] = NTERM[aa] - value
        score[idx["cterm_" + aa]] = CTERM[aa] - value

    # Formic acid provides less hydrophobic ion pairing than TFA. Additional
    # basic sites therefore receive an extra hydration penalty. The normal
    # tryptic C-terminal basic residue is already represented above.
    score[idx["n_basic"]] -= 4.0
    score[idx["cterm_K"]] += 4.0
    score[idx["cterm_R"]] += 4.0

    rows, biases, outputs = [], [], []

    def hinge(vector, threshold, coefficient):
        rows.append(vector.copy())
        biases.append(-threshold)
        outputs.append(coefficient)

    # Gradual compression: adsorption free energy does not translate to a
    # constant increment of gradient time over the whole retention range.
    for threshold, coefficient in [(20.0, -0.27), (30.0, -0.18), (80.0, -0.40)]:
        hinge(score, threshold, coefficient)
    # Very polar peptides approach the early elution region instead of
    # continuing to arbitrarily negative retention times.
    hinge(-score, -10.0, 0.40)
    hinge(-score, 5.0, 0.60)

    length = np.zeros(len(features), dtype=np.float64)
    length[idx["length"]] = 1.0
    hinge(length, 20.0, -0.50)
    hinge(-length, -8.0, -0.80)

    return {
        "W0": score.reshape(1, -1),
        "b": np.array([8.0]),
        "W1": np.array(rows),
        "b1": np.array(biases),
        "W2": np.array([outputs]),
    }
