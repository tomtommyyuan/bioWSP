import numpy as np


def build(features, classes):
    """Hand-set sequence chemistry model; no data, fitting, or external state.

    The class-logit difference increases with evidence for disorder. All
    thresholds and mixing coefficients below are deliberately fixed rules.
    """
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    filters = []
    coefficients = []
    intercept = -0.60

    def vector(mapping):
        return np.array([mapping.get(aa, 0.0) for aa in alphabet], dtype=np.float64)

    def fraction(letters):
        return vector({aa: 1.0 for aa in letters})

    def add(weight, coefficient, *, bias=0.0, pool="mean", window=17):
        filters.append({
            "weight": np.asarray(weight, dtype=np.float32),
            "bias": float(bias),
            "pool": pool,
            "window": int(window),
        })
        coefficients.append(float(coefficient))

    def excess(values, threshold, coefficient, *, width=31, window=17):
        # Center each residue contribution instead of using a negative bias.
        # Padding thus attenuates evidence rather than manufacturing an excess.
        weight = np.tile((values - threshold) / width, (width, 1))
        add(weight, coefficient, window=window)

    # A qualitative chemistry scale, NOT estimated from the evaluation data.
    # Bulky hydrophobes support a buried core; P disrupts regular secondary
    # structure; soluble charged/polar residues favor exposed flexible chains.
    # G is a modest signal because it also occurs in ordered turns. C can
    # stabilize folds through disulfides and metal coordination.
    propensity = vector({
        "A": -0.10, "C": -0.65, "D": 0.40, "E": 0.65,
        "F": -1.00, "G": 0.20, "H": 0.05, "I": -0.95,
        "K": 0.50, "L": -0.85, "M": -0.60, "N": 0.25,
        "P": 0.95, "Q": 0.50, "R": 0.25, "S": 0.45,
        "T": 0.10, "V": -0.75, "W": -1.15, "Y": -0.80,
    })
    # Width-one filters followed by pooling give exact means of the residues
    # that exist, including at protein ends. The shift keeps ReLU linear.
    shift = 1.25
    for window, coefficient in ((9, 0.35), (31, 2.00), (65, 1.15)):
        add((propensity + shift)[None, :], coefficient, window=window)
        intercept -= coefficient * shift

    # Kyte-Doolittle hydropathy, normalized to [0, 1]. This independent
    # physicochemical scale contributes only modest confidence adjustments.
    kd = vector({
        "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5,
        "F": 2.8, "G": -0.4, "H": -3.2, "I": 4.5,
        "K": -3.9, "L": 3.8, "M": 1.9, "N": -3.5,
        "P": -1.6, "Q": -3.5, "R": -4.5, "S": -0.8,
        "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
    })
    hydropathy = (kd + 4.5) / 9.0
    excess(-hydropathy, -0.42, 1.40)
    excess(hydropathy, 0.60, -1.80, width=19)

    # Both signs of net charge: electrostatic repulsion discourages collapse.
    # Mean-pool rectified LOCAL charge, so opposite-charge blocks do not erase
    # one another. A separate total-charge term also recognizes polyampholytes.
    charge = fraction("KR") - fraction("DE")
    for window, coefficient in ((17, 1.00), (65, 0.60)):
        excess(charge, 0.08, coefficient, window=window)
        excess(-charge, 0.08, coefficient, window=window)
    excess(fraction("DEKR"), 0.34, 0.70)

    packing = vector({
        "A": 0.15, "C": 0.80, "F": 1.00, "H": 0.15,
        "I": 1.00, "L": 1.00, "M": 0.85, "T": 0.10,
        "V": 0.95, "W": 1.00, "Y": 0.90,
    })
    excess(-packing, -0.26, 2.00)
    excess(packing, 0.43, -1.60, width=19)
    # Short hydrophobic clusters provide additional evidence of a fold. Mean
    # pooling keeps an isolated binding motif from suppressing a whole IDR.
    excess(packing, 0.60, -0.55, width=5, window=31)

    # Compositionally biased stretches. These are soft, overlapping pieces
    # of evidence, not rules that every polar or proline-containing loop is IDR.
    excess(fraction("P"), 0.08, 1.10)
    excess(fraction("G"), 0.18, 0.70)
    excess(fraction("PSG"), 0.42, 0.70)
    excess(fraction("QN"), 0.32, 0.75)
    excess(fraction("ST"), 0.38, 0.50)

    # Cysteine-rich metal-binding/disulfide domains are an important exception
    # to the tendency of biased, often quite polar sequences to be disordered.
    excess(fraction("C"), 0.07, -2.00)

    # A concentration above roughly a quarter of a window is a simple
    # one-layer proxy for low sequence complexity. Hydrophobic homopolymers
    # receive no such bonus, and glycine's bonus stays conservative.
    for aa, threshold, coefficient in (
        ("D", 0.25, 0.55), ("E", 0.25, 0.45),
        ("G", 0.28, 0.50), ("H", 0.18, 0.35),
        ("K", 0.25, 0.40), ("N", 0.23, 0.75),
        ("P", 0.23, 0.65), ("Q", 0.23, 0.70),
        ("R", 0.25, 0.40), ("S", 0.28, 0.60),
        ("T", 0.28, 0.40),
    ):
        excess(fraction(aa), threshold, coefficient)

    # An aromatic-containing polar repeat can remain disordered if it lacks
    # the aliphatic residues that usually help build a globular core.
    aliphatic = vector({"I": 1.0, "L": 1.0, "V": 1.0, "M": 1.0,
                        "A": 0.25, "C": 0.50})
    excess(-aliphatic, -0.16, 0.90)

    # Coiled coils can be E/K/Q-rich yet ordered. Recognize hydrophobes at
    # alternating three/four-residue spacings across four heptads. P and G
    # weaken the evidence. Pool across the seven possible heptad phases;
    # the bounded, modest correction does not make all charged helices order.
    helix_core = vector({
        "A": 0.35, "C": 0.45, "F": 0.80, "I": 0.90,
        "L": 1.00, "M": 0.90, "V": 0.80, "W": 0.55, "Y": 0.70,
    })
    breakers = vector({"P": 1.80, "G": 0.80})
    core_positions = (0, 3, 7, 10, 14, 17, 21, 24, 28)
    coil = np.tile((-0.52 - breakers) / 29.0, (29, 1))
    for position in core_positions:
        coil[position] += helix_core / len(core_positions)
    add(coil, -0.95, pool="max", window=7)

    # A small terminal prior, explicitly isolated from composition padding.
    add(np.full((31, 20), -1.0 / 31.0), 0.15,
        bias=1.0, pool="none", window=1)

    v = np.zeros((2, len(filters)), dtype=np.float32)
    v[1, :] = coefficients
    return {
        "filters": filters,
        "V": v,
        "b": np.array([0.0, intercept], dtype=np.float32),
    }
