import numpy as np


def build(features, classes):
    """Build a deterministic, hand-written signal-peptide detector.

    All constants below express biochemical preferences. There is no training,
    sampling, file access, or dependence on examples in this function.
    """
    if tuple(classes) != ("no_signal_peptide", "signal_peptide"):
        raise ValueError("Unexpected class order")

    alphabet = "ACDEFGHIKLMNPQRSTVWY"

    def vector(values):
        return np.array([values.get(aa, 0.0) for aa in alphabet], dtype=float)

    # Membrane-compatible residues score positively; charged residues interrupt
    # a signal-peptide core. Alanine contributes less than bulky hydrophobes.
    hydrophobic = vector({
        "A": 0.35, "C": 0.85, "D": -1.90, "E": -1.90,
        "F": 1.00, "G": -0.30, "H": -0.90, "I": 1.05,
        "K": -1.80, "L": 1.15, "M": 0.95, "N": -1.00,
        "P": -1.30, "Q": -1.00, "R": -2.00, "S": -0.30,
        "T": 0.00, "V": 0.90, "W": 0.80, "Y": 0.35,
    })

    # In joint core/cleavage filters, alanine alone cannot provide both strong
    # core evidence and a favorable cleavage motif (e.g. a polyalanine tract).
    joint_core = hydrophobic.copy()
    joint_core[alphabet.index("A")] = 0.20

    minus_three = vector({
        "A": 1.00, "C": 0.70, "D": -0.80, "E": -0.80,
        "F": -0.60, "G": 0.60, "H": -0.40, "I": 0.00,
        "K": -0.90, "L": -0.25, "M": -0.10, "N": 0.10,
        "P": -1.10, "Q": -0.20, "R": -0.90, "S": 0.80,
        "T": 0.70, "V": 0.65, "W": -0.80, "Y": -0.80,
    })
    minus_one = vector({
        "A": 1.00, "C": 0.80, "D": -1.20, "E": -1.20,
        "F": -1.00, "G": 0.80, "H": -0.65, "I": -0.90,
        "K": -1.20, "L": -0.90, "M": -0.90, "N": -0.65,
        "P": -1.50, "Q": -0.65, "R": -1.20, "S": 0.90,
        "T": 0.35, "V": -0.35, "W": -1.00, "Y": -1.00,
    })
    cleavage_region = vector({
        "A": 0.15, "C": 0.10, "D": -0.60, "E": -0.60,
        "F": -0.40, "G": 0.35, "H": -0.20, "I": -0.45,
        "K": -1.00, "L": -0.45, "M": -0.30, "N": 0.25,
        "P": 0.10, "Q": 0.25, "R": -1.00, "S": 0.40,
        "T": 0.30, "V": -0.30, "W": -0.40, "Y": -0.25,
    })
    # Only penalize hydrophobic continuation; a highly charged mature sequence
    # should not receive an arbitrarily large boundary reward.
    continuation = vector({
        "A": 0.10, "C": 0.40, "F": 0.80, "I": 0.90,
        "L": 1.00, "M": 0.70, "V": 0.75, "W": 0.55, "Y": 0.25,
    })

    filters = []
    coefficients = []

    def add(weight, bias, coefficient, start, end):
        filters.append({
            "weight": np.array(weight, dtype=float, copy=True),
            "bias": float(bias),
            "pool": "max",
            "start": int(start),
            "end": int(end),
        })
        coefficients.append(float(coefficient))

    def capped(weight, bias, coefficient, start, end, cap):
        # max relu(s+b) - max relu(s+b-cap) = clip(max(s)+b, 0, cap).
        # The second filter prevents extreme composition from dominating.
        add(weight, bias, coefficient, start, end)
        add(weight, bias - cap, -coefficient, start, end)

    # Core lengths span short signals through long, strongly hydrophobic ones.
    # Normalizing by width gives a common interpretation to all thresholds.
    for width, coefficient, ceiling in (
        (8, 1.10, 0.82), (11, 1.60, 0.82),
        (14, 1.60, 0.78), (17, 0.80, 0.72),
    ):
        weight = np.tile(hydrophobic / width, (width, 1))
        capped(weight, -0.20, coefficient, 0, 17, ceiling - 0.20)

    # Weaker support for cores following a longer N-terminal extension.
    for width, ceiling in ((11, 0.78), (15, 0.74)):
        weight = np.tile(hydrophobic / width, (width, 1))
        capped(weight, -0.25, 0.65, 17, 30, ceiling - 0.25)

    def core_and_cleavage(core_width, tail_width, coefficient,
                          first_cleavage, last_cleavage, last_core_start):
        # c denotes the first mature residue. This ONE filter couples the
        # hydrophobic core, its exit region, and the cleavage motif in space.
        c = core_width + tail_width
        width = c + 4
        weight = np.zeros((width, 20), dtype=float)
        weight[:core_width] += joint_core / core_width
        weight[core_width:c] += 0.14 * cleavage_region / tail_width
        weight[c - 3] += 0.18 * minus_three
        weight[c - 1] += 0.24 * minus_one
        weight[c - 2] += vector({"P": -0.22, "K": -0.06, "R": -0.06})
        weight[c] += vector({"P": -0.25})
        weight[c:c + 4] -= 0.30 * continuation / 4.0
        start = max(0, first_cleavage - c)
        end = min(last_cleavage - c + 1,
                  last_core_start + 1, 70 - width + 1)
        capped(weight, -0.55, coefficient, start, end, 0.65)

    # Variable H-region lengths and 3/5/7-residue cleavage regions avoid an
    # exact-length template. The ranges prioritize the common early signals.
    for core_width, coefficient in ((8, 0.40), (11, 0.60),
                                    (14, 0.65), (17, 0.45)):
        for tail_width in (3, 5, 7):
            core_and_cleavage(core_width, tail_width, coefficient,
                              14, 34, 18)

    # Preserve coverage of the reported longer signals, through cleavage 46.
    for core_width in (11, 15):
        for tail_width in (4, 7):
            core_and_cleavage(core_width, tail_width, 0.38,
                              35, 46, 31)

    # A modest, saturating N-region basic-residue bonus. Large arginine/lysine
    # counts must not make mitochondrial or nuclear targeting look secretory.
    basic = vector({"K": 1.0, "R": 1.0, "H": 0.25})
    weight = np.tile(basic, (8, 1))
    weight[0] = 0.0
    capped(weight, -0.50, 0.12, 0, 1, 2.0)

    # Acidic clusters before the core are unfavorable. Acids immediately after
    # initiator M are tolerated more, and this feature ends before cleavage 14.
    weight = np.tile(vector({"D": 1.0, "E": 1.0}), (11, 1))
    weight[:3] *= 0.35
    capped(weight, -0.75, -0.25, 1, 2, 3.0)

    weight = np.tile(vector({"K": 1.0, "R": 1.0}), (21, 1))
    capped(weight, -4.0, -0.15, 3, 4, 3.0)

    # Sustained hydrophobicity favors an uncleaved membrane anchor. These are
    # modest penalties: real cleavable signals can also have long cores.
    for width, threshold, coefficient in ((21, 0.72, -1.25),
                                           (25, 0.62, -1.50)):
        weight = np.tile(hydrophobic / width, (width, 1))
        capped(weight, -threshold, coefficient, 0, 25, 0.35)

    # A basic cluster directly after a hydrophobic stretch favors a cytosolic
    # membrane-anchor flank. A core without that cluster cannot activate this.
    flank = vector({"K": 0.24, "R": 0.24, "D": -0.06, "E": -0.06})
    for core_width in (12, 16):
        weight = np.zeros((core_width + 7, 20), dtype=float)
        weight[:core_width] = hydrophobic / core_width
        weight[core_width + 1:] = flank
        capped(weight, -1.18, -0.80, 1, 29, 0.60)

    # A late hydrophobic segment alone is weak negative evidence. Keep this
    # bounded because a true signal can precede another transmembrane segment.
    for width, coefficient in ((13, -0.50), (18, -0.65)):
        weight = np.tile(hydrophobic / width, (width, 1))
        capped(weight, -0.40, coefficient, 35, 70 - width + 1, 0.45)

    assert len(filters) == 62
    return {
        "filters": filters,
        "V": np.array([np.zeros(len(filters)), coefficients], dtype=float),
        # A fixed operating point; this constant has no effect on AUROC.
        "b": np.array([0.0, -2.40], dtype=float),
    }
