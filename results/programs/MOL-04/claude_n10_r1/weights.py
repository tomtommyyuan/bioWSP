import numpy as np

# Hand-written solubility model (no fitting).
# Backbone: ESOL-type relation (Delaney 2004; refits on RDKit descriptors):
#   logS ~ c - a*logP - b*MW + c_rb*RB - d*aromatic_proportion
# plus corrections for ionisable / permanently charged groups and crystal-lattice
# (melting point) effects that logP does not see, and hinges (hidden ReLU units)
# that flatten the logP and MW dependence at the extremes.

LINEAR = {
    "calc_logp": -0.70,
    "mol_wt": -0.0055,
    "n_rotatable": 0.03,
    "aromatic_proportion": -0.45,
    # crystal packing: fused/many aromatic rings and H-bond networks raise m.p.
    "n_aromatic_rings": -0.30,
    "amide": -0.2,
    "n_hbd": -0.1,
    "sulfonamide": -0.3,
    "aromatic_nh": -0.3,
    "nitro": -0.2,
    # ionisation in unbuffered water
    "sulfonic_acid": 1.5,
    "quaternary_n": 2.0,
    "net_charge": 0.0,
    "amine_aliphatic": 0.25,
    "carboxylic_acid": 0.0,
    "amidine": 0.3,
}
BIAS = 0.60

# hidden hinge units: (dict of input weights, bias, output weight)
HIDDEN = [
    # very polar compounds: solubility saturates near miscibility (logS ~ 1)
    ({"calc_logp": -1.0}, 0.0, -0.35),
    # very lipophilic compounds: measured logS levels off
    ({"calc_logp": 1.0}, -5.0, 0.25),
    # very large molecules: weaker extra MW penalty
    ({"mol_wt": 1.0}, -500.0, 0.003),
]

USE_HC_AND_FUSED = True
HC_AND_FUSED = [
    # non-aromatic hydrocarbons (alkanes, alkenes, cycloalkanes): Crippen logP
    # under-estimates their hydrophobicity; the unit counts their carbons and is
    # switched off by any heteroatom or aromatic atom
    ({"n_c": 1.0, "n_aromatic_atoms": -30.0, "n_n": -30.0, "n_o": -30.0,
      "n_s": -30.0, "n_p": -30.0, "n_f": -30.0, "n_cl": -30.0, "n_br": -30.0,
      "n_i": -30.0}, 0.0, -0.30),
    # ... capped at 8 carbons (long-chain measurements level off)
    ({"n_c": 1.0, "n_aromatic_atoms": -30.0, "n_n": -30.0, "n_o": -30.0,
      "n_s": -30.0, "n_p": -30.0, "n_f": -30.0, "n_cl": -30.0, "n_br": -30.0,
      "n_i": -30.0}, -8.0, 0.30),
    # fused aromatic systems (naphthalene, anthracene, pyrene, ...): planar
    # stacking gives high m.p.; 6*rings - aromatic atoms ~ 2 per fusion
    ({"n_aromatic_rings": 6.0, "n_aromatic_atoms": -1.0}, -1.0, -0.25),
    # ... capped (at a total of -1.0)
    ({"n_aromatic_rings": 6.0, "n_aromatic_atoms": -1.0}, -5.0, 0.25),
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    hidden = HIDDEN + (HC_AND_FUSED if USE_HC_AND_FUSED else [])
    W0 = np.zeros((1, n))
    for k, v in LINEAR.items():
        W0[0, idx[k]] = v
    b = np.array([BIAS])
    H = len(hidden)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((1, H))
    for j, (w, bb, out) in enumerate(hidden):
        for k, v in w.items():
            W1[j, idx[k]] = v
        b1[j] = bb
        W2[0, j] = out
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
