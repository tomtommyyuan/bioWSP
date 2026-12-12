"""Hand-written aqueous solubility model (logS, log10 mol/L).

Structure: a General-Solubility-Equation-like model (Yalkowsky),
    logS ~ 0.5 - logP - 0.01 * (MP - 25)+
- logP is the Crippen logP, used with a slope below 1 plus a size term, because
  Crippen logP is a noisy, compressed estimate of the true logP.
- the melting point MP is estimated linearly from structure (aromatic rings,
  rigid rings, size, H-bond donors, polar surface, amide/acid groups, heavy
  halogens raise it; rotatable bonds lower it). One ReLU applies the GSE
  penalty only above 25 C (liquids have no crystal-lattice penalty), a second
  ReLU caps the estimate at ~250 C so huge polar molecules are not penalised
  without bound.
- one ReLU softens the logP slope above logP 5 (measured values of very
  lipophilic compounds level off).
- one ReLU adds the Crippen under-estimate of logP for long hydrocarbon chains.
- one ReLU softly caps predictions near +1 logS (a substance cannot dissolve
  much beyond the concentration of the neat liquid).
- ionisable/charged groups that Crippen treats as neutral get a bonus.
"""
import numpy as np


# --- linear part: coefficients on the raw features ---------------------------
LINEAR = {
    "calc_logp": -0.82,
    "mol_wt": -0.004,
    "aromatic_proportion": -0.10,
    # ionisable / permanently charged groups: Crippen treats them as neutral,
    # but in unbuffered water they partly ionise and dissolve better
    "sulfonic_acid": 1.5,
    "quaternary_n": 1.5,
    "amine_aliphatic": 0.35,
    "amidine": 0.5,
    "carboxylic_acid": 0.15,
    # pyridine-type N: well hydrated, Crippen under-rates its polarity
    "aromatic_n": 0.10,
}
INTERCEPT = 0.55

# --- estimated melting point (deg C), linear in the features -----------------
MP_COEF = {
    "n_aromatic_rings": 45.0,
    "n_aliphatic_rings": 20.0,
    "n_heavy": 3.0,
    "n_rotatable": -4.0,
    "n_hbd": 15.0,
    "tpsa": 0.5,
    "amide": 30.0,
    "carboxylic_acid": 40.0,
    "sulfonamide": 40.0,
    "sulfonic_acid": 40.0,
    "amidine": 20.0,
    "aromatic_nh": 30.0,
    "nitro": 15.0,
    "n_cl": 15.0,
    "n_br": 15.0,
    "n_i": 15.0,
    "phenol": 10.0,
    "nitrile": 10.0,
}
MP_INTERCEPT = -40.0
MP_SLOPE = -0.01          # GSE: -0.01 logS per degree above 25 C
MP_LIQUID = 25.0
MP_MAX = 250.0

LOGP_HIGH = 5.0           # above this the Crippen slope is softened
LOGP_HIGH_RELIEF = 0.30

# hydrocarbon-chain carbons: non-aromatic carbons not offset by heteroatoms
# or ring closure; Crippen under-counts each CH2 by ~0.1-0.15 log units
HC_COEF = {"n_c": 1.0, "n_aromatic_atoms": -1.0, "n_o": -3.0, "n_n": -3.0,
           "n_s": -3.0, "n_p": -3.0, "n_rings": -5.0}
HC_BIAS = -1.0
HC_WEIGHT = -0.12

SOFT_CAP = 1.0            # predicted logS above this is pulled back
SOFT_CAP_STRENGTH = 0.7


def _vec(coefs, idx, n):
    v = np.zeros(n)
    for k, c in coefs.items():
        if k in idx:
            v[idx[k]] += c
    return v


def build(features, classes):
    n = len(features)
    idx = {f: i for i, f in enumerate(features)}
    lin = _vec(LINEAR, idx, n)
    W0 = lin.reshape(1, n)
    b = np.array([INTERCEPT])

    rows, biases, outs = [], [], []
    mp = _vec(MP_COEF, idx, n)

    # 1) melting-point penalty above 25 C
    rows.append(mp.copy()); biases.append(MP_INTERCEPT - MP_LIQUID); outs.append(MP_SLOPE)
    # 2) undo the penalty above MP_MAX (caps the MP estimate)
    rows.append(mp.copy()); biases.append(MP_INTERCEPT - MP_MAX); outs.append(-MP_SLOPE)

    lp = np.zeros(n); lp[idx["calc_logp"]] = 1.0
    # 3) very lipophilic: relu(logP - 5) partly undoes the slope
    rows.append(lp); biases.append(-LOGP_HIGH); outs.append(LOGP_HIGH_RELIEF)

    # 4) hydrocarbon chain correction
    rows.append(_vec(HC_COEF, idx, n)); biases.append(HC_BIAS); outs.append(HC_WEIGHT)

    # 5) soft cap on (linear part + linear melting-point term)
    rows.append(lin + MP_SLOPE * mp)
    biases.append(INTERCEPT + MP_SLOPE * (MP_INTERCEPT - MP_LIQUID) - SOFT_CAP)
    outs.append(-SOFT_CAP_STRENGTH)

    W1 = np.array(rows)
    b1 = np.array(biases)
    W2 = np.array(outs).reshape(1, -1)
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
