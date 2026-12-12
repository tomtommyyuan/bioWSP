"""Hand-written retention-time model for tryptic peptides on C18 with a formic-acid gradient.

Structure (Krokhin SSRCalc-style):
  H   = sum_i Rc[aa_i]                      hydrophobicity index (approx. % acetonitrile units)
        - NT_FRAC * Rc[N-terminal aa]       residue next to the free alpha-amine is partly masked
        - long-peptide correction           retention grows sub-linearly with length
  RT  = T_MID + SCALE * (H - H_MID)         linear map to minutes of this gradient
  plus two hidden ReLU units that compress the ends of the scale (early hydrophilic peptides
  pile up near the void, very hydrophobic ones come out in the steep wash after the gradient).
"""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"

# Retention coefficients: approximately Krokhin's SSRCalc (100 A, TFA) values, I and V
# slightly lowered, and K/R/H made far more hydrophilic because formic acid ion-pairs
# much more weakly than TFA (the dev set confirmed this strongly; see FINAL.md).
RC = {
    "W": 11.0, "F": 10.5, "L": 9.6, "I": 7.6, "M": 5.8, "V": 4.4, "Y": 4.0,
    "A": 0.8, "T": 0.4, "P": 0.2, "E": 0.0, "D": -0.5, "C": -0.3, "S": -0.8,
    "Q": -0.9, "G": -0.9, "N": -1.2, "R": -5.0, "H": -6.4, "K": -5.8,
}

NT_FRAC = 0.40          # fraction of a hydrophobic N-terminal residue's coefficient that is lost
LONG_START = 20         # retention per residue starts to saturate beyond this length
LONG_PER_RES = 0.45     # index units lost per residue beyond LONG_START
SHORT_PER_RES = 0.25    # index units lost per residue below 10 residues

H_MID = 18.8            # index of a typical peptide on this scale
T_MID = 34.7            # minutes predicted for H = H_MID (offset set from dev-set offset probes)
SCALE = 0.780           # minutes per index unit (~1 / (0.62 % ACN per min) shrunk by r)

# end-of-scale compression (in minutes of the linear prediction)
T_HIGH, SLOPE_HIGH = 52.0, 0.45   # above T_HIGH, slope reduced by this fraction
T_LOW, SLOPE_LOW = 12.0, 0.45     # below T_LOW, slope reduced by this fraction


def linear_index(features):
    """Weights w, offset c so that H = w @ x + c."""
    idx = {f: i for i, f in enumerate(features)}
    w = np.zeros(len(features))
    for aa in AA:
        w[idx["n_" + aa]] += RC[aa]
        if RC[aa] > 0:
            w[idx["nterm_" + aa]] -= NT_FRAC * RC[aa]
    c = 0.0
    return w, c, idx


def build(features, classes):
    w, c, idx = linear_index(features)
    nf = len(features)
    L = idx["length"]

    # linear prediction in minutes
    W0 = SCALE * w.copy()
    b0 = T_MID + SCALE * (c - H_MID)

    hid_W, hid_b, out_W = [], [], []

    # short / long peptide corrections as ReLUs of length
    e = np.zeros(nf); e[L] = -1.0
    hid_W.append(e); hid_b.append(10.0); out_W.append(-SCALE * SHORT_PER_RES)   # relu(10 - len)
    e = np.zeros(nf); e[L] = 1.0
    hid_W.append(e); hid_b.append(-float(LONG_START)); out_W.append(-SCALE * LONG_PER_RES)  # relu(len - 20)

    # compression at the ends (relu of the linear prediction itself, length corrections ignored)
    hid_W.append(W0.copy()); hid_b.append(b0 - T_HIGH); out_W.append(-SLOPE_HIGH)
    hid_W.append(-W0.copy()); hid_b.append(T_LOW - b0); out_W.append(SLOPE_LOW)

    return {
        "W0": W0.reshape(1, nf),
        "b": np.array([b0]),
        "W1": np.array(hid_W),
        "b1": np.array(hid_b),
        "W2": np.array(out_W).reshape(1, -1),
    }
