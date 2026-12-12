"""Handwritten HCC-versus-cirrhosis serum N-glycome ranking model.

All coefficients are fixed biological heuristics. build() uses only its input
names and numpy; it neither fits parameters nor reads external information.
"""

import numpy as np


def glycan(hexose, hexnac, fucose=0, sialic=0):
    name = f"Hex({hexose})HexNAc({hexnac})"
    if fucose:
        name += f"dHex({fucose})"
    if sialic:
        name += f"NeuAc[+13.0316]({sialic})"
    return name


def build(features, classes):
    """Handwritten serum glycan contrasts; no fitted parameters or data access."""
    idx = {name: i for i, name in enumerate(features)}
    if len(features) != 62 or len(idx) != 62 or len(classes) != 2 or set(classes) != {"lc", "hcc"}:
        raise ValueError("Expected the 62 serum glycans and classes lc/hcc")

    def contrast(positive, negative):
        result = np.zeros(len(features), dtype=np.float64)
        for composition, amount in positive:
            result[idx[glycan(*composition)]] += amount
        for composition, amount in negative:
            result[idx[glycan(*composition)]] -= amount
        return result

    # Sialylated analogues of the NA3Fb / NA2FB HCC glycan contrast.
    # HexNAc5 alone cannot establish branching: Hex6 is a more specific
    # fully galactosylated triantennary composition than Hex5.
    tri_vs_bisected = contrast(
        [((6, 5, 1, 3), .55), ((6, 5, 1, 2), .25),
         ((6, 5, 1, 1), .15), ((6, 5, 2, 3), .05)],
        [((5, 5, 1, 2), .40), ((5, 5, 1, 1), .25),
         ((5, 5, 1, 0), .20), ((4, 5, 1, 0), .10),
         ((3, 5, 1, 0), .05)],
    )
    # Agalactosylated, often immunoglobulin-associated, glycans relative
    # to their fully galactosylated neutral counterparts.
    agalactosylation = contrast(
        [((3, 4, 1, 0), .50), ((3, 4, 0, 0), .15),
         ((3, 5, 1, 0), .25), ((3, 5, 0, 0), .10)],
        [((5, 4, 1, 0), .50), ((5, 4, 0, 0), .15),
         ((5, 5, 1, 0), .25), ((5, 5, 0, 0), .10)],
    )
    # Complete versus partial sialylation of matched complex glycans.
    # This can reflect the liver/acute-phase secretory glycoprotein pool,
    # whereas the neutral agalactosylated species above often reflect IgG.
    sialylation = contrast(
        [((5, 4, 1, 2), .30), ((5, 4, 0, 2), .30),
         ((6, 5, 1, 3), .25), ((6, 5, 0, 3), .15)],
        [((5, 4, 1, 1), .30), ((5, 4, 0, 1), .30),
         ((6, 5, 1, 2), .15), ((6, 5, 0, 2), .10),
         ((6, 5, 1, 1), .10), ((6, 5, 0, 1), .05)],
    )

    # Each contrast has unit positive and negative mass. Equal module weights
    # keep the combined score interpretable without any fitted scale.
    score_weights = tri_vs_bisected + agalactosylation + sialylation
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    W0[classes.index("hcc")] = score_weights / 2.0
    W0[classes.index("lc")] = -score_weights / 2.0
    b = np.zeros(2, dtype=np.float64)
    prior = np.log(310.0 / 112.0)  # Supplied training counts; affects no rankings.
    b[classes.index("hcc")] = prior / 2.0
    b[classes.index("lc")] = -prior / 2.0
    return {"W0": W0, "b": b}
