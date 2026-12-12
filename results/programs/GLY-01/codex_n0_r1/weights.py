import numpy as np


def build(features, classes):
    """Return deterministic, hand-set glycan contrasts with softened input tails.

    Composition tuples below are (Hex, HexNAc, dHex, NeuAc). All strengths,
    pooling coefficients and tail parameters are biological/design priors;
    none were estimated from samples or optimized against labels.
    """
    features, classes = list(features), list(classes)
    if len(features) != 62 or len(set(features)) != 62:
        raise ValueError("Expected 62 distinct glycan features")
    if len(classes) != 2 or set(classes) != {"lc", "hcc"}:
        raise ValueError("Expected the classes lc and hcc")
    idx = {name: i for i, name in enumerate(features)}
    w = np.zeros(len(features), dtype=np.float64)

    def name(composition):
        h, n, f, s = composition
        result = f"Hex({h})HexNAc({n})"
        if f:
            result += f"dHex({f})"
        if s:
            result += f"NeuAc[+13.0316]({s})"
        return result

    def contrast(strength, positive, negative):
        # Each pool has unit total weight: no blanket abundance preference.
        for sign, pool in ((1.0, positive), (-1.0, negative)):
            for composition, fraction in pool:
                w[idx[name(composition)]] += sign * strength * fraction

    # Main GlycoHCC-like motif: fucosylated triantennary versus putative
    # bisected, fucosylated biantennary compositions. Pool sialylation states
    # because the biological contrast should not depend on just one state.
    # These standardized contrasts are NOT reconstructed molar ratios.
    contrast(1.10,
             [((6, 5, 1, 3), 0.55), ((6, 5, 1, 2), 0.30),
              ((6, 5, 1, 1), 0.15)],
             [((5, 5, 1, 2), 0.50), ((5, 5, 1, 1), 0.30),
              ((5, 5, 1, 0), 0.20)])

    # Fucose enrichment within triantennary compositions. This subtracts
    # some shared acute-phase/protein-abundance variation.
    contrast(0.30,
             [((6, 5, 1, 3), 0.60), ((6, 5, 1, 2), 0.25),
              ((6, 5, 1, 1), 0.15)],
             [((6, 5, 0, 3), 0.60), ((6, 5, 0, 2), 0.25),
              ((6, 5, 0, 1), 0.15)])

    # Broader branching signal, relative to common biantennary glycans.
    # Abundant, consistently detected triantennary peaks receive most of
    # this pool; tetraantennary states share the remaining weight.
    contrast(0.55,
             [((6, 5, 0, 3), 0.35), ((6, 5, 0, 2), 0.15),
              ((6, 5, 0, 1), 0.10), ((7, 6, 1, 4), 0.12),
              ((7, 6, 0, 4), 0.12), ((7, 6, 1, 3), 0.06),
              ((7, 6, 0, 3), 0.06), ((7, 6, 1, 2), 0.02),
              ((7, 6, 0, 2), 0.02)],
             [((5, 4, 0, 2), 0.65), ((5, 4, 0, 1), 0.35)])

    # A small matched fucosylation contrast in the tetraantennary family.
    contrast(0.05,
             [((7, 6, 1, 4), 0.50), ((7, 6, 1, 3), 0.30),
              ((7, 6, 1, 2), 0.20)],
             [((7, 6, 0, 4), 0.50), ((7, 6, 0, 3), 0.30),
              ((7, 6, 0, 2), 0.20)])

    # Additional fucose on a well-detected triantennary composition:
    # compatible with outer-arm fucosylation, but not linkage-resolved.
    contrast(0.16,
             [((6, 5, 2, 3), 1.00)],
             [((6, 5, 1, 3), 0.65), ((6, 5, 0, 3), 0.35)])

    # Modest evidence against a bisected-like IgG pattern. Match galactose
    # and fucose counts so agalactosylation alone is not called cancer.
    contrast(0.18,
             [((5, 4, 1, 0), 0.55), ((4, 4, 1, 0), 0.30),
              ((3, 4, 1, 0), 0.15)],
             [((5, 5, 1, 0), 0.55), ((4, 5, 1, 0), 0.30),
              ((3, 5, 1, 0), 0.15)])

    # Biantennary fucosylation is shared with cirrhosis: a small prior only.
    contrast(0.10,
             [((5, 4, 1, 2), 0.65), ((5, 4, 1, 1), 0.35)],
             [((5, 4, 0, 2), 0.65), ((5, 4, 0, 1), 0.35)])

    # Weak corroboration from the corresponding nonfucosylated family.
    contrast(0.10,
             [((5, 4, 0, 2), 0.60), ((5, 4, 0, 1), 0.40)],
             [((5, 5, 0, 2), 0.60), ((5, 5, 0, 1), 0.40)])

    # Robustify each used coordinate independently. For t = 2.5:
    # g(x) = x - 0.85*relu(x-t) + 0.85*relu(-x-t).
    # Thus the slope is 1 centrally and 0.15 beyond either tail. Retaining
    # some tail slope avoids hard saturation and artificial ranking ties.
    active = np.flatnonzero(w)
    hidden = 2 * len(active)
    if not 1 <= hidden <= 64:
        raise ValueError("The hand-set model exceeds the hidden-layer limit")
    W1 = np.zeros((hidden, len(features)), dtype=np.float64)
    b1 = np.full(hidden, -2.5, dtype=np.float64)
    residual = np.zeros(hidden, dtype=np.float64)
    for j, i in enumerate(active):
        W1[2 * j, i] = 1.0
        W1[2 * j + 1, i] = -1.0
        residual[2 * j] = -0.85 * w[i]
        residual[2 * j + 1] = 0.85 * w[i]

    # The given development prevalence sets only the decision threshold.
    # It has no effect on AUROC and is not a calibrated test-cohort prior.
    prior = np.log(310.0 / 112.0)
    direction = np.array([1.0 if c == "hcc" else -1.0 for c in classes])
    return {
        "W0": direction[:, None] * w[None, :] / 2.0,
        "b": direction * prior / 2.0,
        "W1": W1,
        "b1": b1,
        "W2": direction[:, None] * residual[None, :] / 2.0,
    }
