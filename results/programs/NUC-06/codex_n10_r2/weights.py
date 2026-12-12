"""Hand-written enhancer detector; fixed constants, no fitting or external I/O."""
import numpy as np


IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T", "R": "AG", "Y": "CT",
    "S": "CG", "W": "AT", "K": "GT", "M": "AC", "B": "CGT",
    "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT",
}

# Consensus patterns from general transcription-factor binding knowledge.
# Coefficients express qualitative biological priors, not fitted effects.
MOTIFS = [
    ("AP1", "TGASTCA", 0.80),
    ("CREB", "TGACGTCA", 0.50),
    ("ETS", "VCCGGAARY", 0.40),
    ("ETS_core", "MGGAAGT", 0.30),
    ("TEAD", "CATTCC", 0.35),
    ("RUNX", "TGTGGT", 0.30),
]

REPEATS = [
    ("Alu_left", "TAATCCCAGC", -0.80),
    ("Alu_middle", "GGAGGCCGAG", -0.80),
    ("Alu_right", "GCAGTGAGC", -0.80),
    ("Alu_linker", "GGTGAAACC", -0.80),
    ("polyC", "CCCCCCCCCCCC", -0.60),
    ("CA_repeat", "CACACACACACACA", -0.40),
]


def motif_weight(pattern):
    """A consensus-derived PWM, expressed in bits against uniform background."""
    matrix = np.zeros((len(pattern), 4), dtype=float)
    for j, letter in enumerate(pattern):
        allowed = IUPAC[letter]
        n = len(allowed)
        if n == 4:
            continue
        for c, base in enumerate("ACGT"):
            probability = 0.85 / n if base in allowed else 0.15 / (4 - n)
            matrix[j, c] = np.log2(probability / 0.25)
    maximum = matrix.max(axis=1).sum()
    slack = min(6., 0.45 * maximum)
    return matrix / slack, 1. - maximum / slack


def build(features, classes):
    """Hand-specified composition and TF occupancy; no learned parameters."""
    filters = [
        {"weight": np.array([[0., 1., 1., 0.]]), "bias": 0.,
         "pool": "mean", "start": 100, "end": 300},
        {"weight": np.array([[0., 1., 1., 0.]]), "bias": 0.,
         "pool": "mean", "start": 0, "end": 400},
        {"weight": np.array([[0., 1., 0., 0.], [0., 0., 1., 0.]]),
         "bias": -1., "pool": "mean", "start": 80, "end": 319},
    ]
    coefficients = [4., 2., 16.]
    for name, pattern, coefficient in MOTIFS + REPEATS:
        matrix, bias = motif_weight(pattern)
        reverse = matrix[::-1, ::-1].copy()
        orientations = [matrix] if np.array_equal(matrix, reverse) else [matrix, reverse]
        for oriented in orientations:
            width = len(oriented)
            start, end = (0, 401 - width) if name.startswith("Alu_") else (60, 341 - width)
            filters.append({"weight": oriented, "bias": bias, "pool": "max",
                            "start": start, "end": end})
            coefficients.append(coefficient)
    # A short GC-rich tract can mark a regulatory element in a mixed window.
    filters.append({"weight": np.tile([0., 1., 1., 0.], (32, 1)) / 32.,
                    "bias": -0.50, "pool": "max", "start": 0, "end": 369})
    coefficients.append(4.)
    # Accessible regulatory DNA tends to be GC rich and relatively CpG rich.
    # The boundary includes a fixed prior for incidental motif hits.
    positive = classes.index("enhancer")
    V = np.zeros((2, len(filters)), dtype=float)
    b = np.zeros(2, dtype=float)
    V[positive] = coefficients
    b[positive] = -(6. * 0.45 + 16. * 0.025 + 0.50 + 4. * 0.125)
    return {"filters": filters, "V": V, "b": b}
