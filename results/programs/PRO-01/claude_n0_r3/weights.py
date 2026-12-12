"""Hand-written signal-peptide detector (no training).

Biology encoded here (von Heijne's n/h/c model of the Sec signal peptide):
  * n-region: 1-5 residues right after Met, often positively charged (K/R), rarely acidic.
  * h-region: 7-15 strongly hydrophobic residues (L, A, V, F, I ...) starting within the
    first ~25 residues; no charges, few prolines.
  * c-region: 3-7 polar residues ending in the cleavage site with the (-3,-1) rule:
    small neutral residues at -3 and -1 (A >> G, S, C, T), no Pro at -3..+1.
    Cleavage after residue 14-46 (median ~22).
Negatives that look superficially similar:
  * signal anchors / first transmembrane helices: a longer (~18-25) hydrophobic stretch,
    often starting later in the sequence;
  * mitochondrial presequences: amphipathic and Arg-rich, not truly hydrophobic;
  * cytosolic / nuclear proteins: N-termini rich in charged residues (D, E, K, S, ...).
"""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
IDX = {a: i for i, a in enumerate(AA)}

# Hydrophobicity scale tuned to signal-peptide h-regions (roughly Kyte-Doolittle-like,
# rescaled so that L ~ 1 and an average soluble residue ~ 0).
HYD = {
    "L": 1.0, "I": 0.9, "F": 0.9, "V": 0.8, "M": 0.6, "W": 0.6, "A": 0.5, "C": 0.5,
    "G": 0.0, "T": -0.1, "Y": -0.1, "S": -0.2, "P": -0.5, "H": -0.6,
    "Q": -0.8, "N": -0.8, "K": -1.2, "R": -1.2, "E": -1.2, "D": -1.3,
}


def vec(d, default=0.0):
    v = np.full(20, float(default))
    for a, x in d.items():
        v[IDX[a]] = x
    return v


def hyd_vec(scale=1.0):
    return vec({a: scale * x for a, x in HYD.items()})


def hydro_filter(w, bias, start, end, pool="max", scale=1.0):
    W = np.tile(hyd_vec(scale), (w, 1))
    return {"weight": W, "bias": float(bias), "pool": pool, "start": int(start), "end": int(end)}


def cleavage_filter():
    """Window spanning residues c-15 .. c+1 around a cleavage site c (first mature residue).

    j = 0..8   (-15..-7): h-region, half-weight hydrophobicity
    j = 9..11  (-6..-4) : c-region, helix breakers / polar mildly favoured, charges disfavoured
    j = 12     (-3)     : small neutral residue
    j = 13     (-2)     : almost anything but Pro
    j = 14     (-1)     : A >> G, S, C, T
    j = 15     (+1)     : no Pro
    j = 16     (+2)     : no Pro (weak)
    """
    rows = []
    for _ in range(9):
        rows.append(hyd_vec(0.3))
    c_reg = vec({"P": 0.3, "G": 0.25, "S": 0.2, "T": 0.15, "A": 0.15, "Q": 0.1, "N": 0.1,
                 "H": 0.1, "C": 0.1, "L": -0.2, "V": -0.15, "F": -0.2, "Y": 0.0, "W": -0.1,
                 "I": -0.2, "M": -0.1, "R": -0.1, "K": -0.15, "E": -0.25, "D": -0.3})
    for _ in range(3):
        rows.append(c_reg)
    rows.append(vec({"A": 1.0, "V": 0.6, "S": 0.6, "C": 0.6, "T": 0.5, "G": 0.5, "I": 0.3,
                     "L": 0.3, "M": 0.1, "Q": -0.2, "N": -0.3, "H": -0.3, "F": -0.4,
                     "Y": -0.5, "W": -0.5, "R": -0.6, "K": -0.7, "E": -0.7, "D": -0.8,
                     "P": -1.0}))
    rows.append(vec({"P": -0.6, "D": -0.2, "E": -0.1, "K": -0.1}))
    rows.append(vec({"A": 1.5, "G": 0.9, "S": 0.9, "C": 0.9, "T": 0.4, "Q": 0.0, "N": -0.4,
                     "V": -0.5, "L": -0.8, "I": -0.8, "M": -0.6, "H": -0.6, "F": -0.9,
                     "Y": -0.9, "W": -0.9, "R": -0.9, "K": -0.9, "E": -0.9, "D": -0.9,
                     "P": -1.5}))
    rows.append(vec({"P": -1.5, "Q": 0.2, "E": 0.15, "A": 0.15, "D": 0.1, "S": 0.1,
                     "L": -0.1, "I": -0.15, "V": -0.1, "F": -0.15, "M": -0.1}))
    rows.append(vec({"P": -0.4, "L": -0.1, "I": -0.15, "V": -0.1, "F": -0.15}))
    W = np.array(rows)
    # cleavage site c in [14, 46] -> window start t = c - 15 in [0, 31]
    return {"weight": W, "bias": -2.0, "pool": "max", "start": 0, "end": 32}


def nterm_filter():
    """Composition of residues 1..7 (position 0 is Met): K/R favoured, D/E disfavoured.

    Applied only at t = 1, so it is a linear term; the large bias keeps it above the relu.
    """
    v = vec({"K": 0.25, "R": 0.3, "D": -0.45, "E": -0.4, "L": 0.1, "A": 0.05,
             "S": -0.05, "N": -0.1, "Q": -0.05, "P": -0.05, "G": -0.05, "T": -0.05})
    W = np.tile(v, (7, 1))
    return {"weight": W, "bias": 5.0, "pool": "max", "start": 1, "end": 2}


def build(features, classes):
    filters = []
    weights_sp = []

    # 1. Core h-region: hydrophobic 8-residue window starting at residue 1..26.
    filters.append(hydro_filter(8, -3.0, 1, 27))
    weights_sp.append(1.0)

    # 2. Longer h-region view (12 residues) starting at residue 1..24.
    filters.append(hydro_filter(12, -4.0, 1, 25))
    weights_sp.append(0.5)

    # 3. Cleavage site with the (-3,-1) rule downstream of a hydrophobic stretch.
    filters.append(cleavage_filter())
    weights_sp.append(0.8)

    # 4. n-region charge composition.
    filters.append(nterm_filter())
    weights_sp.append(0.6)

    # 5. Transmembrane-length hydrophobic stretch (signal anchor / TM helix): 20 residues.
    #    A signal peptide's h-region is shorter, so a very hydrophobic 20-mer argues against.
    filters.append(hydro_filter(18, -8.0, 0, 53))
    weights_sp.append(-1.0)

    # 6. Hydrophobic stretch far downstream (residues 35-70): a TM helix there points to a
    #    membrane protein without a cleaved signal peptide; mature secreted domains rarely
    #    have one so close to their N-terminus.
    filters.append(hydro_filter(14, -6.0, 35, 57))
    weights_sp.append(-0.4)

    # 7. Very early charge density (residues 1..20 mean of acidic residues): cytosolic/nuclear.
    acid = vec({"D": 1.0, "E": 1.0})
    filters.append({"weight": np.tile(acid, (6, 1)), "bias": -1.0, "pool": "max",
                    "start": 1, "end": 20})
    weights_sp.append(-0.6)

    K = len(filters)
    V = np.zeros((2, K))
    V[1] = np.array(weights_sp)
    # Decision threshold: typical non-SP proteins score ~0-5, signal peptides ~7-10.
    # (Only affects sensitivity/specificity, not the ranking.)
    b = np.array([0.0, -6.5])
    return {"filters": filters, "V": V, "b": b}
