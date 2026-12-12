"""Hand-set model of peptide retention time on C18 (formic acid, 4-35% ACN over 50 min).

Structure (SSRCalc-like):
  HI   = sum_aa Rc[aa] * n_aa + N-terminal corrections + length corrections   (hydrophobicity index, ~%ACN units)
  RT   = T_REF + SLOPE * (HI - HI_REF)                                         (minutes)
  plus ReLU units for (a) compression of very hydrophobic peptides (SSRCalc's HI>38 rule),
  (b) a floor near the start of the gradient and (c) a soft ceiling at the end of the gradient.
Nothing is trained. All numbers are hand-set from chromatography knowledge. SLOPE, T_REF, PER_RES and the
K/R/H coefficients were picked by comparing a few hand-written variants on the dev set (9 dev evaluations;
see FINAL.md).
"""
import numpy as np

# Retention coefficients, after Krokhin's SSRCalc (300 A C18, pH 2), with basic residues made more
# hydrophilic for formic acid (no TFA ion pairing: each extra positive charge costs a lot of retention),
# D/E/Y/P raised a little (carboxyls protonated at pH ~2.7) and a value for carbamidomethyl-Cys.
RC = {
    'W': 11.5, 'F': 10.5, 'L': 9.6, 'I': 8.6, 'M': 6.0, 'V': 5.4, 'Y': 5.0,
    'C': 1.5, 'A': 1.2, 'T': 0.8, 'P': 1.0, 'E': 0.8, 'D': 0.4, 'S': 0.0,
    'Q': -0.4, 'G': -0.3, 'N': -0.6, 'R': -5.0, 'K': -5.4, 'H': -6.5,
}
# A residue at the N-terminus sits next to the charged amine and contributes only part of its Rc.
NTERM_FRACTION = 0.5

# Human proteome amino-acid frequencies (UniProt, percent) used to define a "typical" tryptic peptide.
FREQ = {
    'L': 9.96, 'S': 8.33, 'A': 7.02, 'E': 7.10, 'G': 6.57, 'V': 5.96, 'P': 6.31, 'K': 5.73,
    'R': 5.64, 'T': 5.36, 'D': 4.74, 'I': 4.33, 'Q': 4.77, 'N': 3.59, 'F': 3.65, 'Y': 2.66,
    'H': 2.63, 'C': 2.30, 'M': 2.13, 'W': 1.22,
}

SLOPE = 0.80        # minutes per HI unit
T_REF = 35.9        # minutes: RT of the typical peptide
L_REF = 13.0        # length of the typical peptide
PER_RES = -0.5      # per-residue baseline shift of all Rc (HI units)
HI_KNEE = 38.0      # SSRCalc: above this, HI grows only 70% as fast
KNEE_FRAC = 0.3
LONG_N = 20.0       # SSRCalc: long peptides retained less than the sum of their residues
LONG_PER_RES = 0.5  # HI units lost per residue beyond LONG_N (~0.014 * HI of a long peptide)
SHORT_N = 10.0
SHORT_PER_RES = 0.3  # HI units lost per residue below SHORT_N (~0.027 * HI of a short peptide)
T_FLOOR = 8.0       # earliest elution (minutes)
T_CEIL = 56.0       # gradient end + delay: beyond this, peptides are squeezed out by the wash
CEIL_FRAC = 0.6


def typical_hi():
    """HI of an average tryptic peptide of length L_REF: one C-terminal K/R, internal residues from FREQ."""
    inner = {a: f for a, f in FREQ.items() if a not in 'KR'}
    tot = sum(inner.values())
    mean_rc = sum(RC[a] * f for a, f in inner.items()) / tot
    n_inner = L_REF - 1
    hi = n_inner * mean_rc + 0.5 * (RC['K'] + RC['R'])
    # mean N-terminal correction
    hi += -NTERM_FRACTION * sum(max(RC[a], 0.0) * f for a, f in inner.items()) / tot
    return hi


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    D = len(features)

    # linear hydrophobicity index (without length corrections)
    hi = np.zeros(D)
    for a, r in RC.items():
        hi[idx['n_' + a]] += r
        hi[idx['nterm_' + a]] += -NTERM_FRACTION * max(r, 0.0)
    hi[idx['length']] += PER_RES
    hi_ref = typical_hi() + PER_RES * L_REF

    # base linear prediction (length corrections handled by ReLUs on length)
    w_lin = SLOPE * hi
    b_lin = T_REF - SLOPE * hi_ref

    units_w, units_b, out_w = [], [], []

    def add(w, b, o):
        units_w.append(np.asarray(w, float))
        units_b.append(float(b))
        out_w.append(float(o))

    e_len = np.zeros(D)
    e_len[idx['length']] = 1.0
    # long peptides: -LONG_PER_RES * relu(N - LONG_N)
    add(e_len, -LONG_N, -SLOPE * LONG_PER_RES)
    # short peptides: -SHORT_PER_RES * relu(SHORT_N - N)
    add(-e_len, SHORT_N, -SLOPE * SHORT_PER_RES)
    # compression of very hydrophobic peptides: -KNEE_FRAC * relu(HI - HI_KNEE)
    add(hi, -HI_KNEE, -SLOPE * KNEE_FRAC)

    # pre-clip prediction z = w_lin.x + b_lin + sum(hidden so far)
    # floor / ceiling on approximately the linear part (ignoring the small corrections)
    add(-w_lin, T_FLOOR - b_lin, 1.0)                 # + relu(T_FLOOR - z)
    add(w_lin, b_lin - T_CEIL, -CEIL_FRAC)            # - CEIL_FRAC * relu(z - T_CEIL)

    W0 = w_lin[None, :]
    b = np.array([b_lin])
    W1 = np.stack(units_w)
    b1 = np.array(units_b)
    W2 = np.array(out_w)[None, :]
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
