import numpy as np

# Hand-set solubility model: an ESOL / General-Solubility-Equation style linear core
# (logS ~ -logP - melting-point penalty) with structural corrections that stand in for
# the crystal-lattice (melting point) term, plus ReLU hinge units for known non-linearities
# (solubility ceiling, flattening at high logP, softer size penalty above 400 g/mol).

LINEAR = {
    "calc_logp": -0.76,          # hydrophobicity: the dominant term (GSE slope -1, ESOL -0.63)
    "mol_wt": -0.0050,           # size / cavity cost beyond logP
    "n_rotatable": 0.0,          # flexibility lowers MP but long chains are also under-counted by Crippen
    "aromatic_proportion": -0.45,  # flat aromatic systems -> high MP
    "n_aromatic_rings": -0.15,   # fused / poly-aromatic stacking
    "fraction_csp3": 0.0,
    "amide": -0.30,              # amide H-bond networks raise MP
    "sulfonamide": -0.30,
    "nitro": -0.15,
    "amidine": -0.10,
    "carboxylic_acid": 0.05,
    "amine_aliphatic": 0.50,    # basic amines: partial protonation in water
    "sulfonic_acid": 1.2,        # strong acids, ionised in water
    "quaternary_n": 1.0,
    "net_charge": 0.0,
    "aromatic_nh": -0.15,        # NH heteroaromatics (imidazoles, purines) high MP
    "n_hbd": -0.05,
}
BIAS = 0.35
OFFSET = -0.13  # global shift of the output only (hinge thresholds keep using BIAS)


def _vec(features, d):
    idx = {f: i for i, f in enumerate(features)}
    v = np.zeros(len(features))
    for k, w in d.items():
        if k in idx:
            v[idx[k]] = w
    return v


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    w0 = _vec(features, LINEAR)

    W1 = []
    b1 = []
    W2 = []

    # 1) solubility ceiling: very polar compounds (sugars, polyols) are miscible or ~1 mol/L;
    #    Crippen logP keeps decreasing, so damp the linear prediction above ~0.3.
    W1.append(w0.copy()); b1.append(BIAS - 0.3); W2.append(-0.8)

    # 2) very lipophilic compounds: measured values flatten (detection limits, aggregation)
    r = np.zeros(n); r[idx["calc_logp"]] = 1.0
    W1.append(r); b1.append(-4.0); W2.append(0.35)
    W1.append(r.copy()); b1.append(-7.0); W2.append(0.2)

    # 3) large molecules (dyes, pigments, big drugs): lattice energy keeps growing with size
    r = np.zeros(n); r[idx["mol_wt"]] = 1.0
    W1.append(r); b1.append(-400.0); W2.append(0.003)

    return {
        "W0": w0.reshape(1, n),
        "b": np.array([BIAS + OFFSET]),
        "W1": np.array(W1),
        "b1": np.array(b1),
        "W2": np.array(W2).reshape(1, -1),
    }
