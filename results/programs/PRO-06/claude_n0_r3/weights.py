"""Hand-written GOR-style secondary-structure model (no training).

Three wide linear filters (one per class) hold position-dependent log-propensities of each amino acid for
helix / strand / coil, i.e. a GOR-I style "directional information" sum over a window around the residue.
A large positive bias keeps each of them above zero so the relu is inactive and the filters stay linear;
the bias is removed again in `b`.  The class priors are added in `b` as well.

A few small non-linear filters add evidence the single-residue sum cannot see: the hydrophobic moment of a
helix (period 3.6 residues, 100 degrees per residue) and the alternation of hydrophobic/polar residues of an
amphipathic beta strand (period 2).  They only add a little evidence when the pattern is strong.
"""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"

# Fraction of each class (from TASK.md).
PRIOR = {"helix": 0.318, "strand": 0.216, "coil": 0.466}

# Conformational propensities P(aa | class) / P(aa), from the classic Chou-Fasman tables as revised with
# later DSSP-based statistics (written from memory).
HELIX_PROP = dict(A=1.41, C=0.66, D=0.90, E=1.45, F=1.02, G=0.48, H=0.95, I=1.05, K=1.20, L=1.34,
                  M=1.36, N=0.72, P=0.42, Q=1.30, R=1.22, S=0.78, T=0.76, V=0.92, W=1.04, Y=0.95)
STRAND_PROP = dict(A=0.76, C=1.30, D=0.55, E=0.72, F=1.40, G=0.75, H=1.05, I=1.75, K=0.80, L=1.15,
                   M=1.10, N=0.62, P=0.42, Q=0.92, R=0.95, S=0.90, T=1.22, V=1.85, W=1.35, Y=1.48)

# Hydrophobicity (Fauchere-Pliska octanol scale), centred.  P and G set to neutral for the moment filters.
HYDRO = dict(A=0.31, C=1.54, D=-0.77, E=-0.64, F=1.79, G=0.0, H=0.13, I=1.80, K=-0.99, L=1.70,
             M=1.23, N=-0.60, P=0.72, Q=-0.22, R=-1.01, S=-0.04, T=0.26, V=1.22, W=2.25, Y=0.96)


def _coil_prop():
    # Propensities must average to 1 over the classes: sum_s P(s) * prop_s(aa) = 1.
    out = {}
    for a in AA:
        r = (1.0 - PRIOR["helix"] * HELIX_PROP[a] - PRIOR["strand"] * STRAND_PROP[a]) / PRIOR["coil"]
        out[a] = max(r, 0.2)
    return out


def _profile(half, decay):
    return {j: decay[abs(j)] if abs(j) < len(decay) else 0.0 for j in range(-half, half + 1)}


def build(features, classes):
    coil_prop = _coil_prop()
    logp = {
        "helix": np.array([np.log(HELIX_PROP[a]) for a in AA]),
        "strand": np.array([np.log(STRAND_PROP[a]) for a in AA]),
        "coil": np.array([np.log(coil_prop[a]) for a in AA]),
    }
    idx = {a: i for i, a in enumerate(AA)}

    half = 8                      # window of 17 residues, t-8 .. t+8
    w = 2 * half + 1
    # How much a residue at offset j still tells about the state of the centre residue.
    decay = {
        "helix": [1.0, 0.90, 0.78, 0.64, 0.50, 0.36, 0.24, 0.14, 0.07],
        "strand": [1.0, 0.85, 0.65, 0.45, 0.30, 0.18, 0.10, 0.05, 0.02],
        "coil": [1.0, 0.75, 0.50, 0.35, 0.22, 0.13, 0.08, 0.05, 0.03],
    }

    LIN_BIAS = 30.0
    filters = []
    for cls in ("helix", "strand", "coil"):
        prof = _profile(half, decay[cls])
        W = np.zeros((w, 20))
        for j in range(-half, half + 1):
            W[j + half] = prof[j] * logp[cls]
        if cls == "helix":
            # Asymmetries of helix ends.  Offset j > 0 means the residue lies after t (C-terminal side).
            for j in range(-half, half + 1):
                p = prof[j]
                r = j + half
                if j > 0:
                    # Proline after t would sit inside the helix that contains t: worse.
                    W[r, idx["P"]] *= 1.3
                    # Glycine just after t is often the C' cap that ends the helix: milder penalty.
                    if j <= 4:
                        W[r, idx["G"]] *= 0.7
                    # Helix dipole: basic residues at the C-terminal end, acidic ones less so.
                    for a in "KRH":
                        W[r, idx[a]] += 0.08 * p
                    for a in "DE":
                        W[r, idx[a]] -= 0.05 * p
                elif j < 0:
                    # Proline before t can be the N1 residue of the helix: milder penalty.
                    if j >= -4:
                        W[r, idx["P"]] *= 0.6
                    # N-cap residues (S, T, D, N) just before the helix; acidic residues of the first turn.
                    for a in "DE":
                        W[r, idx[a]] += 0.08 * p
                    for a in "KR":
                        W[r, idx[a]] -= 0.05 * p
                    if j >= -4:
                        for a in "STDN":
                            W[r, idx[a]] *= 0.85
        filters.append({"weight": W, "bias": LIN_BIAS, "pool": "none", "window": 1})

    # Hydrophobic-moment filters.
    h = np.array([HYDRO[a] for a in AA])
    h = h - 0.45
    h[idx["P"]] = 0.0
    h[idx["G"]] = 0.0
    n_helix_mom = 0
    hh = 5  # 11-residue helix window
    for phase in (0.0, 90.0, 180.0, 270.0):
        W = np.zeros((2 * hh + 1, 20))
        for j in range(-hh, hh + 1):
            W[j + hh] = np.cos(np.deg2rad(100.0 * j + phase)) * h
        filters.append({"weight": W, "bias": -1.5, "pool": "mean", "window": 3})
        n_helix_mom += 1
    n_strand_mom = 0
    sh = 3  # 7-residue strand window
    for sign in (1.0, -1.0):
        W = np.zeros((2 * sh + 1, 20))
        for j in range(-sh, sh + 1):
            W[j + sh] = sign * ((-1.0) ** j) * h
        filters.append({"weight": W, "bias": -2.0, "pool": "mean", "window": 3})
        n_strand_mom += 1

    K = len(filters)
    V = np.zeros((3, K))
    V[0, 0] = 1.0
    V[1, 1] = 1.0
    V[2, 2] = 1.0
    for k in range(3, 3 + n_helix_mom):
        V[0, k] = 0.10
    for k in range(3 + n_helix_mom, K):
        V[1, k] = 0.12

    # Remove the linearising bias, add log priors; strand is the least reliable class, so it is
    # given slightly less room (the per-residue sums are over-confident because neighbours are correlated).
    b = np.array([
        np.log(PRIOR["helix"]) - 0.10,
        np.log(PRIOR["strand"]) - 0.05,
        np.log(PRIOR["coil"]),
    ]) - LIN_BIAS

    order = {"helix": 0, "strand": 1, "coil": 2}
    perm = [order[c] for c in classes]
    return {"filters": filters, "V": V[perm], "b": b[perm]}
