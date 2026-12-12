import numpy as np

# Hand-set model of binding ddG (kcal/mol, positive = weaker binding) for single substitutions.
#
# Structure (prediction = W0 @ x + b + W2 @ relu(W1 @ x + b1)):
#   * a small baseline (most non-interface substitutions change binding only a little, slightly positive),
#   * one gated hidden unit per wild-type residue type that passes the side chain's buried surface only when
#     the replaced residue is of that type: relu(buried + BIG*wt_r - BIG - t).  Its output weight is a
#     residue-specific "kcal per buried A^2", taken from the alanine-scanning hot-spot literature
#     (Trp, Tyr, Arg, Asp, Ile most important; Ser, Thr, Gln, Lys, Glu weakest per area),
#   * proximity / contact-count units for residues in or right next to the interface (second shell),
#   * a fully-buried-in-complex bonus (O-ring: residues occluded from solvent in the complex matter most),
#   * corrections for non-alanine replacements: partial retention of contacts by the new side chain,
#     Gly/Pro backbone penalties, steric clash for larger residues at buried sites, charge reversal.

GLOBAL_SCALE = 0.6

# kcal/mol per A^2 of side-chain surface buried by the partner, for removal of the wild-type side chain
SLOPE = {
    'W': 0.0150, 'Y': 0.0130, 'R': 0.0110, 'F': 0.0105, 'I': 0.0115, 'L': 0.0090, 'M': 0.0085,
    'D': 0.0130, 'E': 0.0085, 'K': 0.0080, 'H': 0.0100, 'N': 0.0090, 'Q': 0.0075,
    'S': 0.0070, 'T': 0.0080, 'V': 0.0085, 'P': 0.0095, 'G': 0.0090, 'C': 0.0090, 'A': 0.0070,
}

# small intrinsic offsets by wild-type residue (applied everywhere, mostly matters off-interface)
WT_OFFSET = {
    'W': 0.15, 'Y': 0.10, 'R': 0.05, 'F': 0.10, 'I': 0.10, 'L': 0.10, 'M': 0.05,
    'D': 0.05, 'E': 0.00, 'K': 0.00, 'H': 0.05, 'N': 0.00, 'Q': 0.00,
    'S': 0.00, 'T': 0.00, 'V': 0.05, 'P': 0.10, 'G': 0.15, 'C': 0.10, 'A': 0.00,
}

# offsets by replacing residue (relative to Ala)
MUT_OFFSET = {
    'A': 0.0, 'G': 0.25, 'P': 0.45, 'C': 0.05, 'D': 0.10, 'E': 0.05, 'K': 0.05, 'R': 0.05,
    'H': 0.05, 'N': 0.05, 'Q': 0.0, 'S': 0.05, 'T': 0.05, 'V': 0.0, 'I': 0.0, 'L': 0.0,
    'M': 0.0, 'F': 0.0, 'Y': 0.0, 'W': 0.05,
}

AA = 'ACDEFGHIKLMNPQRSTVWY'


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    BIG = 400.0
    units_w = []
    units_b = []
    out = []

    def unit(coefs, bias, w2):
        v = np.zeros(n)
        for k, c in coefs.items():
            v[idx[k]] += c
        units_w.append(v)
        units_b.append(bias)
        out.append(w2)

    # 1) residue-gated buried-surface units (20)
    t = 5.0
    for r in AA:
        unit({'sasa_buried_A2': 1.0, 'wt_' + r: BIG}, -BIG - t, SLOPE[r])

    # 2) proximity: relu(7 - min_dist) for second-shell / contact residues
    unit({'min_dist_partner_A': -1.0}, 7.0, 0.05)

    # 3) contact count with the partner beyond a few atoms
    unit({'partner_atoms_5A': 1.0}, -4.0, 0.012)

    # 4) O-ring: buried by partner and little left exposed in the complex
    unit({'sasa_buried_A2': 1.0, 'sasa_bound_A2': -1.5}, -20.0, 0.004)

    # 5) non-Ala replacements keep part of the contacts: relu(buried - BIG*mut_A - t) with negative weight
    #    retention is larger the less side chain is lost (Y->F, R->K, E->Q keep most of it)
    unit({'sasa_buried_A2': 1.0, 'd_sidechain_heavy_atoms': 8.0, 'mut_A': -BIG}, -t, -0.0075)
    #    ... but a bigger new side chain does not retain more than the old one had
    unit({'d_sidechain_heavy_atoms': 8.0, 'mut_A': -BIG}, 0.0, 0.0075)

    # 6) larger residue placed at a packed / buried interface site -> clash
    unit({'d_sidechain_heavy_atoms': 1.0, 'sasa_buried_A2': 0.02, 'mut_A': -BIG}, -1.5, 0.07)

    # 7) charge changes at the interface (either sign): gated by buried surface
    unit({'d_formal_charge': 1.0, 'sasa_buried_A2': 0.02}, -1.5, 0.30)
    unit({'d_formal_charge': -1.0, 'sasa_buried_A2': 0.02}, -1.5, 0.30)

    # 8) mutation of a residue packed in its own side's core (fold destabilisation leaks into binding)
    unit({'own_side_atoms_8A': 1.0, 'sasa_unbound_A2': -0.5}, -130.0, 0.006)

    W1 = np.array(units_w)
    b1 = np.array(units_b)
    W2 = np.array(out)[None, :] * GLOBAL_SCALE

    W0 = np.zeros((1, n))
    for r in AA:
        W0[0, idx['wt_' + r]] += WT_OFFSET[r] * GLOBAL_SCALE
        W0[0, idx['mut_' + r]] += MUT_OFFSET[r] * GLOBAL_SCALE
    b = np.array([0.05])

    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
