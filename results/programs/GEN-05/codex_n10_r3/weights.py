"""Hand-specified genetic prior for cross-population LD retention."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("ld_retained")
    negative = classes.index("ld_not_retained")
    w0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    # High source LD and short distance favor an intact shared haplotype.
    # Minor frequencies make the compatibility prior invariant to LD phase.
    prior = {
        "source_r2": 0.9,
        "abs_af_difference_source": 0.025,
        "abs_af_difference_target": -0.15,
        "abs_af_shift_index": -0.1,
        "abs_af_shift_tag": -0.1,
        "log1p_distance_bp": -0.20,
    }
    for name, coefficient in prior.items():
        w0[positive, idx[name]] = coefficient / 2.0
        w0[negative, idx[name]] = -coefficient / 2.0
    b[positive] = -0.5
    b[negative] = 0.5
    # The published percentile spans approximately align the two MAF scales.
    tag_scale = (1.67 + 1.67) / (1.71 + 1.68)
    offset = 1.67 - 1.68 * tag_scale
    gap = np.zeros(len(features), dtype=np.float64)
    gap[idx["maf_target_index"]] = 1.0
    gap[idx["maf_target_tag"]] = -tag_scale
    mean = np.zeros(len(features), dtype=np.float64)
    mean[idx["maf_target_index"]] = 0.5
    mean[idx["maf_target_tag"]] = 0.5 * tag_scale
    rows = [gap, -gap]
    biases = [offset, -offset]
    effects = [-4.0, -4.0]
    # For minor frequencies p <= q, r2_max = p(1-q)/(q(1-p)).
    # Near equality, r2_max >= .8 needs |p-q| <= -log(.8)*m*(1-m).
    # Approximate the unknown raw MAF scaling by mean .255 and SD .145;
    # the supplied target percentiles then span roughly .01 to .50 MAF.
    # Tangents cover rare, low, and moderate minor frequencies. The rare
    # tangent has half weight because raw scaling is only approximate.
    # Progressively reduce the allowance for unobserved recombination as
    # the frequency-imposed ceiling approaches the label threshold.
    for ceiling, penalty in ((0.95, 2.0), (0.90, 3.0), (0.80, 6.0)):
        c = -np.log(ceiling)
        for anchor, reliability in ((0.03, 0.5), (0.10, 1.0), (0.30, 1.0)):
            slope = c * (1.0 - 2.0 * anchor)
            intercept = (slope * 0.255 + c * anchor * anchor) / 0.145
            intercept -= slope * offset / 2.0
            for sign in (1.0, -1.0):
                rows.append(sign * gap - slope * mean)
                biases.append(sign * offset - intercept)
                effects.append(-penalty * reliability)
    # Source r2 can fall below one purely because its MAFs differ, even
    # with D'=1. Credit that frequency explanation before transferring LD.
    source_tag_scale = (1.55 + 1.93) / (1.56 + 1.93)
    source_offset = 1.93 - 1.93 * source_tag_scale
    source_gap = np.zeros(len(features), dtype=np.float64)
    source_gap[idx["maf_source_index"]] = 1.0
    source_gap[idx["maf_source_tag"]] = -source_tag_scale
    for sign in (1.0, -1.0):
        rows.append(sign * source_gap)
        biases.append(sign * source_offset)
        effects.append(4.0)
    # Almost perfect European LD is extra evidence of an intact haplotype;
    # the published upper standardized value for source r2 is about 1.35.
    for knot, credit in ((0.75, 0.60), (1.15, 1.20)):
        source_ld = np.zeros(len(features), dtype=np.float64)
        source_ld[idx["source_r2"]] = 1.0
        rows.append(source_ld)
        biases.append(-knot)
        effects.append(credit)
    # Recombination exposure grows with physical distance. Its log-distance
    # effect flattens for very close pairs and steepens for distant pairs.
    for knot, penalty in ((-0.50, 0.55), (0.75, 0.35)):
        distance = np.zeros(len(features), dtype=np.float64)
        distance[idx["log1p_distance_bp"]] = 1.0
        rows.append(distance)
        biases.append(-knot)
        effects.append(-penalty)
    w1 = np.asarray(rows, dtype=np.float64)
    b1 = np.asarray(biases, dtype=np.float64)
    w2 = np.zeros((len(classes), len(rows)), dtype=np.float64)
    w2[positive] = np.asarray(effects) / 2.0
    w2[negative] = -w2[positive]
    return {"W0": w0, "b": b, "W1": w1, "b1": b1, "W2": w2}
