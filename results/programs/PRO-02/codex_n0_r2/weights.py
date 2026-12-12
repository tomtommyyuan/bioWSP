import numpy as np


def build(features, classes):
    """Hand-written sequence priors; no training, data access, or randomness.

    The two rows are ordered, disordered, as specified in TASK.md. The
    disordered logit combines composition at several scales with a few
    rectified biochemical rules. All coefficients below are fixed by hand.
    """
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    index = {aa: i for i, aa in enumerate(alphabet)}
    filters = []
    coefficients = []
    intercept = -0.85

    def vector(values):
        return np.array([values.get(aa, 0.0) for aa in alphabet], dtype=float)

    def indicator(letters):
        return vector({aa: 1.0 for aa in letters})

    def add(weight, coefficient, bias=0.0, pool="none", window=1):
        filters.append({
            "weight": np.asarray(weight, dtype=float),
            "bias": float(bias),
            "pool": pool,
            "window": int(window),
        })
        coefficients.append(float(coefficient))

    def linear_mean(values, window, coefficient):
        # A width-one nonnegative embedding survives ReLU unchanged. Pooling
        # gives an EXACT local mean, including truncated terminal windows.
        nonlocal intercept
        offset = max(0.0, -float(np.min(values)))
        add((values + offset)[None, :], coefficient,
            pool="mean", window=window)
        intercept -= coefficient * offset

    def excess(values, threshold, width, coefficient,
               pool="mean", window=31):
        # Threshold each existing residue, rather than adding a fixed bias.
        # Thus padding cannot itself create enrichment or depletion.
        row = (values - threshold) / width
        add(np.tile(row, (width, 1)), coefficient, pool=pool, window=window)

    # Rounded qualitative disorder propensities: proline breaks regular
    # secondary structure; charged/polar residues favor solvent exposure;
    # bulky hydrophobes and cysteine favor packing or disulfide stabilization.
    # These are deliberately hand-set scores, not estimated log odds.
    propensity = vector({
        "A": 0.00, "C": -0.80, "D": 0.45, "E": 0.70,
        "F": -0.80, "G": 0.30, "H": 0.10, "I": -0.75,
        "K": 0.55, "L": -0.60, "M": -0.50, "N": 0.35,
        "P": 1.00, "Q": 0.50, "R": 0.40, "S": 0.50,
        "T": 0.20, "V": -0.60, "W": -1.00, "Y": -0.65,
    })
    for window, coefficient in ((9, 0.65), (31, 2.05), (65, 1.90)):
        linear_mean(propensity, window, coefficient)

    # Kyte-Doolittle hydropathy, mapped from [-4.5, 4.5] to [0, 1].
    # The fixed charge/hydropathy boundary H=(1.151+|charge|)/2.785
    # provides a complementary physical prior. Use modest weight because
    # propensity already contains much of the same information.
    hydropathy = (vector({
        "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5,
        "F": 2.8, "G": -0.4, "H": -3.2, "I": 4.5,
        "K": -3.9, "L": 3.8, "M": 1.9, "N": -3.5,
        "P": -1.6, "Q": -3.5, "R": -4.5, "S": -0.8,
        "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
    }) + 4.5) / 9.0
    linear_mean(1.151 / 2.785 - hydropathy, 65, 0.80 * 2.785)
    charge = indicator("KR") - indicator("DE")
    # ReLU(q)+ReLU(-q) is |q|: positive and negative polyelectrolytes
    # receive the same bonus. Mean pooling stabilizes the 31-residue estimate.
    excess(charge, 0.0, 31, 0.80)
    excess(-charge, 0.0, 31, 0.80)

    # A stretch depleted of side chains capable of making a hydrophobic
    # core is more likely disordered. Alanine contributes weakly to packing.
    packing = indicator("CFILMVWY") + 0.25 * indicator("A")
    excess(-packing, -0.28, 31, 3.00)
    excess(packing, 0.40, 21, -1.80)

    # Strong nearby core evidence modestly reduces scores of exposed loops.
    # The small coefficient limits the influence of a short binding motif.
    core = packing - 0.30 * indicator("P") - 0.08 * indicator("G")
    excess(core, 0.44, 21, -1.60, pool="max", window=33)

    # Rectified group enrichments retain information that a single average
    # can lose: flexible/helix-breaking, polar, and highly charged sequences.
    excess(indicator("GSP"), 0.45, 21, 1.70)
    excess(indicator("QNST"), 0.55, 31, 1.40)
    excess(indicator("DEKR"), 0.40, 31, 1.10)

    # Low complexity is useful primarily when the enriched residue is
    # compatible with disorder. Hydrophobic homopolymers get no such bonus;
    # helix-compatible alanine gets only a weak one. The 30% threshold is
    # intentionally well above ordinary single-residue abundances.
    complexity_bonus = {
        "A": 0.30, "D": 1.00, "E": 1.00, "G": 1.60,
        "H": 0.70, "K": 1.00, "N": 1.40, "P": 1.40,
        "Q": 1.40, "R": 1.00, "S": 1.40, "T": 0.80,
    }
    for aa, coefficient in complexity_bonus.items():
        excess(indicator(aa), 0.30, 21, coefficient)

    # Multiple cysteines suggest a disulfide-rich or metal-stabilized domain.
    # A pair in a 31-residue window is insufficient to activate this rule.
    excess(indicator("C"), 2.0 / 31.0, 31, -4.00)

    # Sustained high hydropathy, with few prolines, is characteristic of a
    # membrane-spanning helix. This also handles alanine-rich hydrophobic runs.
    membrane = hydropathy - 0.80 * indicator("P")
    excess(membrane, 0.64, 19, -3.00, pool="max", window=9)

    # Four heptads: favor hydrophobic a/d positions, and penalize hydrophobes
    # at other positions plus helix breakers everywhere. Max over seven
    # centers removes dependence on heptad phase. Charged coiled coils can
    # otherwise look like IDRs to all the composition features above.
    helix_hydrophobe = vector({
        "A": 0.35, "F": 0.70, "I": 1.00, "L": 1.00,
        "M": 1.00, "V": 0.80, "W": 0.70, "Y": 0.50,
    })
    heptad = np.zeros((28, 20), dtype=float)
    helix_breaker = 1.80 * indicator("P") + 0.80 * indicator("G")
    for j in range(28):
        if j % 7 in (0, 3):
            heptad[j] = helix_hydrophobe / 8.0
        else:
            heptad[j] = -0.35 * helix_hydrophobe / 20.0
        heptad[j] -= helix_breaker / 28.0
    add(heptad, -2.40, bias=-0.48, pool="max", window=7)

    # Collagen is an important exception to "G/P-rich means disordered".
    # Require a sustained G-X-Y register together with proline at X/Y.
    # Glycine at X/Y is penalized, so poly-G and RGG repeats do not match.
    # Pure proline also cannot match. The three-center max covers all phases.
    collagen = np.zeros((30, 20), dtype=float)
    for j in range(30):
        if j % 3 == 0:
            collagen[j] = -0.50 / 10.0
            collagen[j, index["G"]] = 1.0 / 10.0
        else:
            collagen[j, index["P"]] = 1.0 / 20.0
            collagen[j, index["G"]] = -1.0 / 20.0
    add(collagen, -7.00, bias=-1.05, pool="max", window=3)

    # A small terminal prior, expressed entirely through missing context.
    # It is much weaker than composition or a structured-sequence motif.
    add(np.full((31, 20), -1.0 / 31.0), 0.35, bias=1.0)

    output = np.zeros((2, len(filters)), dtype=float)
    output[1] = np.asarray(coefficients, dtype=float)
    return {
        "filters": filters,
        "V": output,
        "b": np.array([0.0, intercept], dtype=float),
    }
