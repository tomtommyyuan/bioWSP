"""Hand-written retention-time model for tryptic peptides, C18, 0.1% formic acid, 4-35% ACN in 50 min.

Structure (all constants set by hand, nothing fitted):
  1. A hydrophobicity index U = sum of per-residue retention coefficients (formic-acid flavour of the
     Guo/Hodges/Krokhin SSRCalc-type coefficients, in "%ACN-like" units), with
       - a reduced contribution of the N-terminal residue (next to the charged alpha-amine),
       - a penalty for very short peptides and a compression for long peptides (retention grows
         sub-linearly with length).
  2. A linear map of U to minutes, anchored with the Biognosys iRT peptides
     (RT ~ 20 min + 0.27 min per iRT unit on this 0.62 %ACN/min gradient).
  3. Two ReLU units that bend the ends of the scale: peptides cannot elute before the column dead
     time (~7 min), and very hydrophobic ones are compressed near the end of the gradient / wash.
"""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"

# Retention coefficients, %ACN-like units, formic acid (basic residues more hydrophilic than in TFA).
RC = {
    "W": 10.0, "F": 9.0, "L": 8.2, "I": 7.2, "M": 5.3, "V": 4.7, "Y": 4.6,
    "C": 1.3,   # carbamidomethyl-Cys
    "A": 1.3, "P": 1.0, "E": 0.6, "T": 0.4,
    "D": -0.3, "Q": -0.5, "S": -0.6, "G": -0.6, "N": -1.0,
    "R": -2.4, "K": -3.0, "H": -3.6,
}

# Fraction of a residue's (positive) hydrophobic contribution lost when it is the N-terminal residue.
NTERM_LOSS = 0.50

# Length corrections, in U units.
SHORT_N, SHORT_PEN = 10.0, 0.6     # per residue below SHORT_N
LONG_N, LONG_PEN = 15.0, 0.8       # per residue above LONG_N

# Map to minutes.
MIN_PER_U = 0.78
U_REF = 20.0      # index value mapped to RT_REF
RT_REF = 30.0

# End-of-scale bends.
EARLY_KNEE, EARLY_GAIN = 13.0, 0.55   # below the knee, pull predictions up (dead time ~7 min)
LATE_KNEE, LATE_GAIN = 50.0, 0.45     # above the knee, compress (gradient ends at ~50-55 min)


def _linear_index(features):
    """Return (w, c): the index U = w @ x + c."""
    idx = {f: i for i, f in enumerate(features)}
    w = np.zeros(len(features))
    for a in AA:
        w[idx["n_" + a]] += RC[a]
        if RC[a] > 0:
            w[idx["nterm_" + a]] -= NTERM_LOSS * RC[a]
    return w, 0.0


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    nf = len(features)
    wu, cu = _linear_index(features)

    # Linear part in minutes: RT_REF + MIN_PER_U * (U - U_REF)
    W0 = MIN_PER_U * wu
    b = RT_REF + MIN_PER_U * (cu - U_REF)

    rows, biases, outs = [], [], []

    # Short-peptide penalty: -SHORT_PEN * relu(SHORT_N - length)
    r = np.zeros(nf); r[idx["length"]] = -1.0
    rows.append(r); biases.append(SHORT_N); outs.append(-MIN_PER_U * SHORT_PEN)

    # Long-peptide compression: -LONG_PEN * relu(length - LONG_N)
    r = np.zeros(nf); r[idx["length"]] = 1.0
    rows.append(r); biases.append(-LONG_N); outs.append(-MIN_PER_U * LONG_PEN)

    # Linear prediction without bends (for the end-of-scale units).  The length terms are
    # piecewise linear, so approximate them here by their linear part only (they matter little
    # at the extremes compared with composition).
    lin_w = W0.copy(); lin_b = b

    # Early bend: + EARLY_GAIN * relu(EARLY_KNEE - lin)
    rows.append(-lin_w); biases.append(EARLY_KNEE - lin_b); outs.append(EARLY_GAIN)
    # Late bend: - LATE_GAIN * relu(lin - LATE_KNEE)
    rows.append(lin_w.copy()); biases.append(lin_b - LATE_KNEE); outs.append(-LATE_GAIN)

    W1 = np.array(rows, dtype=float)
    b1 = np.array(biases, dtype=float)
    W2 = np.array(outs, dtype=float).reshape(1, -1)
    return {
        "W0": W0.reshape(1, -1).astype(float),
        "b": np.array([b], dtype=float),
        "W1": W1,
        "b1": b1,
        "W2": W2,
    }
