import numpy as np

# Hand-set solubility model (no fitting).
#
# Backbone: an ESOL / General-Solubility-Equation style linear model,
#   logS ~ a - b*logP - c*MW - d*aromatic_proportion
# using the Crippen logP (which compresses the logP scale, so the slope is < 1),
# plus corrections for things Crippen logP does not capture:
#   * melting-point / crystal-packing penalties (aromatic rings, fused rings,
#     strong H-bond networks of amides / aromatic NH / nitro groups);
#   * ionisable groups that dissolve partly ionised in water
#     (acids, basic amines, amidines, sulfonic acids, quaternary N);
#   * heavy halogens, whose mass the MW term over-penalises;
# and three hinge units:
#   * long hydrophobic chains (Crippen underestimates logP of CH2 chains);
#   * flattening at very low logP (solubility saturates near miscibility);
#   * flattening at very high logP (measured values level off).

LINEAR = {
    "calc_logp": -0.74,
    "mol_wt": -0.0062,
    "aromatic_proportion": -0.50,
    "n_aromatic_rings": -0.12,
    "n_aliphatic_rings": -0.05,
    "n_rotatable": 0.01,
    "n_cl": -0.10,
    "n_br": 0.15,
    "n_i": 0.30,
    "n_f": 0.0,
    "carboxylic_acid": 0.15,
    "amine_aliphatic": 0.50,
    "amine_aromatic": 0.30,
    "amidine": 0.50,
    "sulfonic_acid": 1.80,
    "quaternary_n": 2.00,
    "phenol": 0.60,
    "hydroxyl": 0.15,
    "amide": -0.20,
    "aromatic_nh": -0.40,
    "aromatic_n": -0.15,
    "nitro": -0.15,
    "sulfonamide": -0.10,
}
INTERCEPT = 0.40

# hidden units: (dict of input weights, bias, output weight)
HIDDEN = [
    # hydrocarbons / halocarbons without any N, O, S or P: Crippen underestimates
    # the logP of their non-aromatic carbons, so extra penalty per such carbon.
    # Any heteroatom switches the unit off.
    ({"n_c": 1.0, "n_aromatic_atoms": -1.0, "n_o": -30.0, "n_n": -30.0,
      "n_s": -30.0, "n_p": -30.0, "n_cl": -1.0, "n_br": -1.0, "n_i": -1.0,
      "n_f": -0.5}, -2.0, -0.25),
    # low-logP flattening (below clogP = -1.5 the gain in solubility slows)
    ({"calc_logp": -1.0}, -1.5, -0.35),
    # high-logP flattening (above clogP = 6 measured values level off)
    ({"calc_logp": 1.0}, -6.0, 0.25),
    # brick-dust: many aromatic rings -> high melting point
    ({"n_aromatic_rings": 1.0}, -2.0, -0.25),
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    W0 = np.zeros((1, n))
    for k, v in LINEAR.items():
        W0[0, idx[k]] = v
    b = np.array([INTERCEPT])
    H = len(HIDDEN)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((1, H))
    for h, (w, bias, out) in enumerate(HIDDEN):
        for k, v in w.items():
            W1[h, idx[k]] = v
        b1[h] = bias
        W2[0, h] = out
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
