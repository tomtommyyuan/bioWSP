"""Hand-set model of the binding ddG (kcal/mol, positive = weaker binding) of a single substitution.

Structure of the model (no fitting; every constant below is a prior from the alanine-scanning /
hot-spot literature: Bogan & Thorn 1998, Clackson & Wells 1995, Kortemme & Baker 2002, Moreira 2007):

  ddG = baseline
        + sum over wild-type residue types  k_wt  * buried_SASA       (gated hidden units, one per wt type)
        + sum over mutant residue types     dk_mut * buried_SASA      (gated hidden units, correction
                                                                        for substitutions other than to Ala)
        + occlusion bonus for residues the complex buries completely (O-ring / hot-spot effect)
        + small terms for partner contacts, own-side packing and mutant-specific backbone effects

Gating trick: relu(k * s + M * onehot - M) equals k * s when the one-hot is 1 and 0 otherwise,
as long as M > k * max(s).  The buried SASA is >= 0 so the unit is exactly linear in its gate.
"""
import numpy as np

# Average loss (kcal/mol per square angstrom of surface the partner buries) when the wild-type
# side chain is truncated to Ala.  Per-type averages of interface alanine scans divided by the
# typical buried area of each residue type; aromatics and Arg are the classic hot-spot residues,
# Asp more than Glu, small residues little.
K_WT = {
    'W': 0.0170, 'Y': 0.0140, 'R': 0.0115, 'F': 0.0120, 'I': 0.0115, 'L': 0.0105,
    'D': 0.0130, 'H': 0.0110, 'K': 0.0085, 'E': 0.0095, 'M': 0.0095, 'N': 0.0095,
    'Q': 0.0085, 'V': 0.0095, 'T': 0.0080, 'S': 0.0065, 'P': 0.0090, 'C': 0.0090,
    'G': 0.0080, 'A': 0.0060,
}

# Correction (same units) when the new residue is not Ala.  Negative = the new side chain keeps
# part of the interactions (large / similar residues); positive = extra damage (Gly and Pro alter
# the backbone, charges inserted into a buried interface pay desolvation).
DK_MUT = {
    'A': 0.0, 'G': +0.0030, 'P': +0.0060,
    'S': 0.0, 'T': -0.0010, 'C': -0.0010, 'V': -0.0020,
    'L': -0.0035, 'I': -0.0035, 'M': -0.0035, 'F': -0.0040, 'Y': -0.0040, 'W': -0.0040,
    'N': -0.0010, 'Q': -0.0020, 'H': -0.0020,
    'D': +0.0005, 'E': -0.0005, 'K': -0.0020, 'R': -0.0025,
}

BASE = 0.12          # far from the interface substitutions barely change binding
SCALE = 0.75     # shrink towards the median: MAE rewards it on a heavy-tailed target


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    aas = 'ACDEFGHIKLMNPQRSTVWY'
    M = 50.0  # gate constant; k * 250 A^2 < 5 for every k used

    W0 = np.zeros((1, n))
    b = np.array([BASE])
    rows, b1, w2 = [], [], []

    def unit(weights, bias, out):
        r = np.zeros(n)
        for name, v in weights.items():
            r[idx[name]] += v
        rows.append(r)
        b1.append(bias)
        w2.append(out)

    s = 'sasa_buried_A2'
    # 1) wild-type specific loss proportional to buried area
    for a in aas:
        unit({s: SCALE * K_WT[a], 'wt_' + a: M}, -M, 1.0)
    # 2) mutant specific correction (signed output weight, unit itself stays positive)
    for a in aas:
        dk = DK_MUT[a]
        if dk == 0.0:
            continue
        unit({s: SCALE * abs(dk), 'mut_' + a: M}, -M, float(np.sign(dk)))
    # 3) occlusion: surface buried by the partner beyond what remains exposed in the complex,
    #    fully buried residues in the interface centre are hot spots
    unit({s: 1.0, 'sasa_bound_A2': -2.0}, -20.0, SCALE * 0.0040)
    # 4) close partner contacts (second signal for hot spots, saturating through the cap below)
    unit({'partner_atoms_5A': 1.0}, 0.0, SCALE * 0.012)
    unit({'partner_atoms_5A': 1.0}, -20.0, -SCALE * 0.012)
    # 5) tightly packed own side (core-like residue: mutation also perturbs local structure)
    unit({'own_side_atoms_8A': 1.0}, -110.0, 0.003)
    # 6) close to but not buried by the partner: small second-shell effect
    unit({'min_dist_partner_A': -1.0}, 6.0, 0.03)

    # linear backbone/mutant terms independent of burial
    W0[0, idx['mut_P']] += 0.35
    W0[0, idx['mut_G']] += 0.15
    W0[0, idx['wt_G']] += 0.10
    W0[0, idx['wt_P']] += 0.10

    W1 = np.array(rows)
    return {
        'W0': W0,
        'b': b,
        'W1': W1,
        'b1': np.array(b1),
        'W2': np.array(w2)[None, :],
    }
