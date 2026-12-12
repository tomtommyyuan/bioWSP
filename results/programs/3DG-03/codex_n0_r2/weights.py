import numpy as np


def build(features, classes):
    """Hand-specified contact-detection score; no fitting or external inputs.

    The detected logit is a distance term, two peak-presence terms, and
    capped contributions from nine histone measurements. The other logit
    is zero. ReLU corrections implement the caps exactly.
    """
    idx = {name: i for i, name in enumerate(features)}
    expected = {
        "log10_distance",
        "other_end_enhancer_fraction",
        "other_end_h3k4me1_fraction",
        "other_end_h3k27ac_fraction",
        "other_end_h3k4me1_signal",
        "other_end_h3k27ac_signal",
        "bait_h3k4me1_fraction",
        "bait_h3k27ac_fraction",
        "bait_h3k4me1_signal",
        "bait_h3k27ac_signal",
        "bait_h3k4me1_present",
        "bait_h3k27ac_present",
    }
    if len(features) != 12 or set(features) != expected:
        raise ValueError("Expected the twelve named contact features")
    if len(classes) != 2 or set(classes) != {"not_detected", "detected"}:
        raise ValueError("Expected not_detected and detected classes")

    detected = classes.index("detected")
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)

    # Log genomic separation is the primary physical and detection prior.
    # One standardized unit of distance reduces the score by 1.35.
    W0[detected, idx["log10_distance"]] = -1.35

    # Missing promoter signals are imputed to zero; presence provides a
    # separate, modest activity term without inventing an absent signal.
    W0[detected, idx["bait_h3k4me1_present"]] = 0.12
    W0[detected, idx["bait_h3k27ac_present"]] = 0.38

    # A conservative offset for a rare detected class. It affects the
    # score > 0 operating point, never AUPRC or AUROC; it is not calibrated.
    b[detected] = -4.05

    # (feature, score weight, lower cap, upper cap), all chosen by hand.
    # Acetylation has more weight than H3K4me1. Coverage gets less weight
    # than enrichment, and the nearly redundant enhancer coverage columns
    # share a small total weight. Caps limit extrapolation in skewed tails.
    terms = (
        ("other_end_enhancer_fraction", 0.10, -0.85, 2.50),
        ("other_end_h3k4me1_fraction", 0.04, -2.00, 1.00),
        ("other_end_h3k27ac_fraction", 0.04, -0.85, 2.50),
        ("other_end_h3k4me1_signal", 0.16, -2.50, 2.00),
        ("other_end_h3k27ac_signal", 0.32, -1.50, 2.50),
        ("bait_h3k4me1_fraction", 0.08, -1.10, 2.00),
        ("bait_h3k27ac_fraction", 0.16, -0.50, 2.50),
        ("bait_h3k4me1_signal", 0.12, -2.50, 2.50),
        ("bait_h3k27ac_signal", 0.24, -2.00, 2.50),
    )
    H = 2 * len(terms)
    W1 = np.zeros((H, len(features)), dtype=np.float64)
    b1 = np.zeros(H, dtype=np.float64)
    W2 = np.zeros((2, H), dtype=np.float64)

    for term_number, (name, weight, lower, upper) in enumerate(terms):
        column = idx[name]
        lo_unit = 2 * term_number
        hi_unit = lo_unit + 1
        W0[detected, column] = weight

        # clip(x, lower, upper) = x + relu(lower-x) - relu(x-upper).
        W1[lo_unit, column] = -1.0
        b1[lo_unit] = lower
        W2[detected, lo_unit] = weight
        W1[hi_unit, column] = 1.0
        b1[hi_unit] = -upper
        W2[detected, hi_unit] = -weight

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
