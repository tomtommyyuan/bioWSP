"""Hand-set sequence disorder model; no training, files, or randomness.

All tables, thresholds, and coefficients are biological heuristics. Local
nonlinear corrections supplement a broad mean of residue packing/disorder
propensities. Output row zero is ordered and row one is disordered.
"""

import numpy as np


AA = "ACDEFGHIKLMNPQRSTVWY"


def build(features, classes):
    filters = []
    coefficients = []

    def add(values, width, coefficient, bias=0.0, pool="none", window=1):
        values = np.asarray(values, dtype=float)
        filters.append({
            "weight": np.tile(values / width, (width, 1)),
            "bias": float(bias), "pool": pool, "window": window,
        })
        coefficients.append(float(coefficient))

    def signed(values, width, coefficient, pool="none", window=1):
        add(values, width, coefficient, pool=pool, window=window)
        add(-np.asarray(values), width, -coefficient, pool=pool, window=window)

    def indicator(letters):
        return np.array([float(aa in letters) for aa in AA])

    # The published TOP-IDP scale: a residue's tendency to promote disorder.
    top_idp = np.array([
        .060, .020, .192, .736, -.697, .166, .303, -.486, .586, -.326,
        -.397, .007, .987, .318, .180, .341, .059, -.121, -.884, -.510,
    ])
    # Cysteine stabilizes globular folds and metal/disulfide-rich domains.
    top_idp[AA.index("C")] = -.55
    # A hand-set scale reflects side-chain packing: aromatics and
    # large aliphatics favor cores; glycine and small polar residues favor
    # exposed, flexible regions. It tempers charged helix-formers.
    packing = np.array([
        .10, -.55, .35, .20, -.75, .65, -.15, -.40, .15, -.45,
        -.30, .25, .40, .00, -.20, .30, .05, -.25, -1.05, -.65,
    ])
    disorder_propensity = .25 * top_idp + .75 * packing
    # Broad composition establishes domain context without making every
    # solvent-exposed loop an entire IDR.
    signed(disorder_propensity, 31, 5.0, pool="mean", window=65)

    # Hydrophobic patches can nucleate a stable core. Excess proline and charge
    # oppose that interpretation even when one hydrophobic residue is present.
    core = indicator("FILMVWY") + .65 * indicator("C")
    add(core, 21, -3.0, bias=-.28, pool="mean", window=21)
    add(core, 9, -1.0, bias=-.44, pool="mean", window=25)

    # A large charge imbalance disfavors a compact state. Both signs count.
    charge = indicator("KR") - indicator("DE")
    add(charge, 31, 2.0, bias=-.10, pool="mean", window=25)
    add(-charge, 31, 2.0, bias=-.10, pool="mean", window=25)

    # Compositionally biased, flexible segments; concentration above background
    # matters more than a single occurrence in a well-packed fold.
    add(indicator("P"), 21, 2.0, bias=-.09, pool="mean", window=21)
    add(indicator("GS"), 21, 1.8, bias=-.30, pool="mean", window=25)
    add(indicator("QN"), 21, 1.8, bias=-.22, pool="mean", window=25)

    # Approximate low complexity with convex excess-composition terms. Avoid
    # rewarding hydrophobic homopolymers, which often form helices/membranes.
    for aa in "DEGKPQRS":
        add(indicator(aa), 21, .8, bias=-.20, pool="mean", window=21)

    # Several cysteines in a short interval often mark a zinc-binding or
    # disulfide-stabilized domain, even if its connecting loops are polar.
    add(indicator("C"), 21, -2.0, bias=-.075, pool="mean", window=21)

    # Highly charged polyampholytes can remain expanded even with no net charge.
    add(indicator("DEKR"), 31, 1.5, bias=-.35, pool="mean", window=25)

    # Hydrophobic a/d positions repeated through four heptads support a coiled
    # coil. Proline and glycine interrupt the helix. Max pooling removes phase.
    heptad = np.zeros((28, 20), dtype=float)
    helix_core = indicator("ILMV") + .8 * indicator("FWY") + .4 * indicator("A")
    for j in range(28):
        if j % 7 in (0, 3):
            heptad[j] += helix_core / 8.
        heptad[j] -= (4. * indicator("P") + indicator("G")) / 28.
    filters.append({"weight": heptad, "bias": -.60, "pool": "max", "window": 7})
    coefficients.append(-2.0)

    # Missing neighbors identify actual sequence termini, whose short tails
    # have fewer stabilizing contacts. This is independent of the AA sequence.
    add(-np.ones(20), 21, .4, bias=1.)

    return {
        "filters": filters,
        "V": np.array([np.zeros(len(filters)), coefficients]),
        "b": np.array([0., -.6]),
    }
