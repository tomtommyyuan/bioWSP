import numpy as np

# Hand-set linear coefficients (logS units per unit of feature).
# Core is an ESOL / General-Solubility-Equation style model:
#   logS ~ intercept - a*logP - b*MW (size / cavity) - c*aromaticity (crystal packing, melting point)
# plus group corrections for effects Crippen logP misses (ionisable groups,
# strong crystal lattices from H-bond networks, planar fused aromatics).
LINEAR = {
    "calc_logp": -0.75,
    "mol_wt": -0.0055,
    "n_rotatable": 0.03,
    "aromatic_proportion": -0.45,
    # melting-point proxies: fused / multiple aromatic rings pack well
    "n_aromatic_rings": -0.15,
    # H-bonded crystal lattices (amides, sulfonamides, NH heteroaromatics) raise mp
    "amide": -0.35,
    "n_hbd": -0.1,
    "sulfonamide": -0.2,
    "aromatic_nh": -0.2,
    # ionisable groups: measured water solubility includes some ionisation
    "carboxylic_acid": 0.25,
    "amine_aliphatic": 0.35,
    "sulfonic_acid": 1.0,
    "quaternary_n": 2.0,
    "net_charge": 0.0,
    "amidine": 0.3,
    "hydroxyl": 0.1,
    "phenol": 0.3,
}
INTERCEPT = 0.16

# Hidden units: (name, {feature: weight}, bias, output weight)
HIDDEN = [
    # very hydrophobic compounds: Crippen logP overshoots for big molecules and
    # measured values level off; soften the slope above logP ~ 6
    # very hydrophilic compounds: solubility saturates (sugars, polyols are ~1 M
    # solids, not 1000 M); flatten the logP slope below logP ~ -1
    ("logp_low", {"calc_logp": -1.0}, -1.0, -0.5),
    # very lipophilic compounds: Crippen logP overshoots for big molecules and
    # measured values level off near the detection limits
    ("logp_high", {"calc_logp": 1.0}, -4.0, 0.3),
    ("logp_vhigh", {"calc_logp": 1.0}, -7.0, 0.2),
    # size penalty saturates for very large molecules
    ("mw_high", {"mol_wt": 1.0}, -400.0, 0.0045),
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    W0 = np.zeros((1, n))
    for f, w in LINEAR.items():
        W0[0, idx[f]] = w
    b = np.array([INTERCEPT])
    out = {"W0": W0, "b": b}
    if HIDDEN:
        H = len(HIDDEN)
        W1 = np.zeros((H, n))
        b1 = np.zeros(H)
        W2 = np.zeros((1, H))
        for h, (_, ws, bias, ow) in enumerate(HIDDEN):
            for f, w in ws.items():
                W1[h, idx[f]] = w
            b1[h] = bias
            W2[0, h] = ow
        out.update({"W1": W1, "b1": b1, "W2": W2})
    return out
