"""Hand-specified LD-transfer ranking model; no training or data access."""

import numpy as np


def build(features, classes):
    """Return a deterministic linear model with soft LD-compatibility hinges."""
    idx = {name: i for i, name in enumerate(features)}
    retained = classes.index("ld_retained")
    classes.index("ld_not_retained")
    n = len(features)

    def vector(terms):
        result = np.zeros(n, dtype=np.float64)
        for name, value in terms.items():
            result[idx[name]] = value
        return result

    W0 = np.zeros((len(classes), n), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    W0[retained] = vector({
        "source_r2": 0.95,
        "log1p_distance_bp": -0.72,
        "maf_source_index": 0.10,
        "maf_source_tag": 0.10,
        "maf_target_index": -0.08,
        "maf_target_tag": -0.08,
        "abs_af_shift_index": -0.05,
        "abs_af_shift_tag": -0.05,
    })
    # The supplied class counts set only an intercept, not a fitted parameter.
    # The resulting score is a ranking score, not a calibrated probability.
    b[retained] = np.log(15313.0 / 39163.0)

    rows, offsets, effects = [], [], []

    def hinge(row, offset, effect):
        rows.append(row)
        offsets.append(offset)
        effects.append(effect)

    # Align target MAF coordinates using their supplied 1st/99th percentiles.
    # These are approximate comparable standardized coordinates, NOT recovered
    # raw allele frequencies. Keeping a small dead zone avoids overreacting to
    # rounding and to differences between the two marginal distributions.
    tag_scale = (1.67 - (-1.67)) / (1.71 - (-1.68))
    tag_offset = -1.67 - tag_scale * (-1.68)
    difference = vector({
        "maf_target_index": 1.0,
        "maf_target_tag": -tag_scale,
    })
    difference_offset = -tag_offset
    mean = vector({
        "maf_target_index": 0.5,
        "maf_target_tag": 0.5 * tag_scale,
    })
    mean_offset = 0.5 * tag_offset

    # For minor frequencies p <= q, the largest attainable r^2 is
    # p*(1-q)/(q*(1-p)). Thus similar MAFs are necessary, with substantially
    # tighter absolute agreement needed at low MAF. Marginal frequencies do
    # not establish actual LD, so source LD and distance still affect ranking.
    # Each pair of hinges treats the two possible mismatch directions alike.
    # The thresholds/slopes below are deliberately hand-chosen soft priors in
    # standardized units; they do not pretend to compute the exact r^2 bound.
    for sign in (-1.0, 1.0):
        hinge(sign * difference, sign * difference_offset - 0.025, -3.5)

    # Constant, middle-frequency, and low-frequency compatibility boundaries.
    # At mean MAF coordinate zero, their mismatch tolerances are .35, .30,
    # and .28 standard deviations. The last tightens to .04 at mean -1.5.
    for tolerance, frequency_slope, penalty in (
        (0.35, 0.0, 18.0),
        (0.30, 0.075, 12.0),
        (0.28, 0.16, 16.0),
    ):
        for sign in (-1.0, 1.0):
            hinge(
                sign * difference - frequency_slope * mean,
                sign * difference_offset - tolerance
                - frequency_slope * mean_offset,
                -penalty,
            )

    # Near-perfect source LD is more persuasive than merely passing a source
    # tagging threshold. This is a broad hinge, not an assumed exact maximum.
    hinge(vector({"source_r2": 1.0}), -0.75, 0.85)

    # Very short distance has diminishing additional benefit. Long distance
    # gets an extra penalty, especially for common (typically older) alleles.
    hinge(vector({"log1p_distance_bp": -1.0}), -1.8, -0.25)
    hinge(
        vector({"log1p_distance_bp": 1.0}) + 0.35 * mean,
        -0.25 + 0.35 * mean_offset,
        -0.30,
    )

    W1 = np.stack(rows)
    b1 = np.asarray(offsets, dtype=np.float64)
    W2 = np.zeros((len(classes), len(rows)), dtype=np.float64)
    W2[retained] = np.asarray(effects, dtype=np.float64)
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
