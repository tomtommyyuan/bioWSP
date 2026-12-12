import numpy as np

# Hand-written solubility model (no fitting).
#
# Core: a General-Solubility-Equation / ESOL-style relation
#   logS ~ c0 - a*logP - (crystal-lattice penalty) + corrections
# The GSE says logS = 0.5 - logP - 0.01*(MP - 25).  We have no melting point,
# so the lattice term is replaced by structural proxies that are known to
# raise melting points (aromatic rings, molecular size, H-bond donors in
# amides/ureas), while flexibility (rotatable bonds, sp3 character) lowers it.
#
# Crippen logP is noisy (it under-estimates the hydrophobicity of saturated
# hydrocarbons and over-estimates the logP of polar, H-bonding molecules), so
# its coefficient is below 1 and two corrections are added: an extra
# per-carbon penalty and a small positive TPSA term.

LINEAR = {
    "calc_logp": -0.66,
    "mol_wt": -0.0030,
    "n_c": -0.12,              # Crippen under-counts hydrophobicity of C-H
    "n_cl": -0.12,             # ... and of chlorine / bromine on carbon
    "n_br": -0.10,
    "tpsa": 0.009,             # Crippen over-estimates logP of polar molecules
    "n_aromatic_rings": -0.36, # planar aromatic rings -> high melting point
    "aromatic_proportion": -0.15,
    "n_rotatable": 0.02,       # flexibility -> lower melting point
    "fraction_csp3": 0.10,
    "n_hbd": -0.08,            # H-bond donors stabilise the crystal
    "amide": -0.15,
    "amine_aromatic": -0.10,   # NH on heteroaromatics (triazines, purines) -> high MP
    "amine_aliphatic": 0.35,   # basic amines partly protonated in water
    "carboxylic_acid": 0.10,   # partly ionised in unbuffered water
    "sulfonic_acid": 1.6,      # strong acid, essentially fully ionised
    "quaternary_n": 1.5,       # permanent cation
    "nitro": -0.10,            # nitroaromatics pack well
}
BIAS = 0.70

# Soft limits applied to the linear score through ReLU units:
#  * above CAP_HI the slope is reduced (water-miscible compounds saturate,
#    logS rarely exceeds ~1.5)
#  * below CAP_LO the slope is reduced (extreme predictions are shrunk
#    toward the data, as errors of the descriptors grow there)
CAP_HI, SLOPE_HI = 0.3, 0.55
CAP_LO, SLOPE_LO = -7.0, 0.30


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    w = np.zeros(n)
    for k, v in LINEAR.items():
        if k in idx:
            w[idx[k]] = v

    W0 = w.reshape(1, n).astype(np.float64)
    b = np.array([BIAS], dtype=np.float64)

    W1 = np.stack([w, -w]).astype(np.float64)          # (2, n)
    b1 = np.array([BIAS - CAP_HI, -(BIAS - CAP_LO)])    # relu(L-hi), relu(lo-L)
    W2 = np.array([[-SLOPE_HI, SLOPE_LO]], dtype=np.float64)
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
