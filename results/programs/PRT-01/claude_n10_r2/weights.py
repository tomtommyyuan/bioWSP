"""Hand-set retention-time model for tryptic peptides on C18 with a formic-acid / acetonitrile gradient.

Structure (all constants written by hand, nothing fitted):
  1. A hydrophobicity index HI (in "% acetonitrile-like" units) = sum of per-residue retention
     coefficients (SSRCalc / Krokhin-style values, adjusted for formic acid instead of TFA: the basic
     residues lose the TFA ion pair and become more hydrophilic), plus N-terminal-position corrections
     (a residue next to the charged N-terminal amine contributes less hydrophobic surface).
  2. Length corrections (short peptides retain less than additive, very long ones too) and a compression of
     very high HI values, as hinge (ReLU) units.
  3. A linear map HI -> minutes for the 4-35 % ACN / 50 min gradient, plus soft floor / ceiling hinges
     for the column void / end of gradient.

No weights were fitted. Two global constants (SLOPE, INTERCEPT) and three one-step choices
(the per-residue baseline LEN_W and the strength of the basic-residue penalties) were adjusted by hand
after reading dev-set scores; see FINAL.md.
"""
import numpy as np

# Per-residue retention coefficients (HI units).
RC = {
    'W': 12.0, 'F': 10.5, 'L': 9.6, 'I': 8.4, 'M': 5.8, 'V': 5.0, 'Y': 6.0,
    'A': 1.5, 'T': 0.8, 'P': 1.5, 'E': 1.0, 'D': 0.5, 'C': 1.0,
    'S': 0.0, 'Q': -0.3, 'G': -0.3, 'N': -0.6,
    'R': -4.2, 'H': -5.5, 'K': -4.8,
}
# Extra contribution when the residue sits at the N-terminus (added to RC of that residue).
NTERM_FRAC = 0.5          # hydrophobic N-terminal residues lose about half of their contribution
NTERM_BASIC = -0.5        # basic residue next to the N-terminal amine: slightly more hydrophilic
HI0 = 0.0                 # constant offset of HI
LEN_W = -0.6            # per-residue baseline (backbone) term: longer peptides gain less than additive

# Length corrections (HI units per residue beyond the hinge)
SHORT_HINGE, SHORT_W = 10.0, -0.45
LONG_HINGE, LONG_W = 20.0, -0.6
# Compression of very hydrophobic peptides
HIGH_HINGE, HIGH_W = 31.3, -0.3

# HI -> minutes
SLOPE = 0.905
INTERCEPT = 17.76
FLOOR, FLOOR_W = 9.0, 0.5       # below FLOOR minutes, the prediction is pulled back up
CEIL, CEIL_W = 58.0, -0.5   # above CEIL minutes, pulled back down


def hi_vector(features):
    idx = {f: i for i, f in enumerate(features)}
    w = np.zeros(len(features))
    w[idx['length']] += LEN_W
    for aa, rc in RC.items():
        w[idx['n_' + aa]] += rc
        nt = 'nterm_' + aa
        if nt in idx:
            if aa in 'KRH':
                w[idx[nt]] += NTERM_BASIC
            elif rc > 0:
                w[idx[nt]] += -NTERM_FRAC * rc
    return w, idx


def build(features, classes):
    hw, idx = hi_vector(features)
    n = len(features)
    L = np.zeros(n)
    L[idx['length']] = 1.0

    rows, biases, outs = [], [], []
    # length hinges (in HI units)
    rows.append(-L); biases.append(SHORT_HINGE); outs.append(SHORT_W * SLOPE)
    rows.append(L); biases.append(-LONG_HINGE); outs.append(LONG_W * SLOPE)
    # high-HI compression
    rows.append(hw.copy()); biases.append(HI0 - HIGH_HINGE); outs.append(HIGH_W * SLOPE)
    # floor / ceiling on the linear prediction in minutes
    lin_w = SLOPE * hw
    lin_b = SLOPE * HI0 + INTERCEPT
    rows.append(-lin_w); biases.append(FLOOR - lin_b); outs.append(FLOOR_W)
    rows.append(lin_w); biases.append(lin_b - CEIL); outs.append(CEIL_W)

    return {
        'W0': lin_w.reshape(1, n).astype(np.float64),
        'b': np.array([lin_b], dtype=np.float64),
        'W1': np.array(rows, dtype=np.float64),
        'b1': np.array(biases, dtype=np.float64),
        'W2': np.array(outs, dtype=np.float64).reshape(1, -1),
    }
