"""Hand-set LD transfer score; no fitting or data access."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("ld_retained")
    W0 = np.zeros((len(classes), len(features)), dtype=float)
    b = np.zeros(len(classes), dtype=float)

    # Equal treatment of the index and tag: the biological pair is unordered.
    linear = {
        "source_r2": 0.9,
        "log1p_distance_bp": -0.15,
    }
    for name, value in linear.items():
        W0[positive, idx[name]] = value
    # Align the reported 1st/99th percentile MAF ranges, then penalize
    # disagreement in minor-allele frequency. This also permits negative LD.
    row = np.zeros(len(features), dtype=float)
    row[idx["maf_target_index"]] = 1.0
    row[idx["maf_target_tag"]] = -3.34 / 3.39
    offset = 1.67 - 1.68 * 3.34 / 3.39
    mean_row = np.zeros(len(features), dtype=float)
    mean_row[idx["maf_target_index"]] = 0.5
    mean_row[idx["maf_target_tag"]] = 0.5 * 3.34 / 3.39
    mean_offset = -0.5 * offset
    rows = [row, -row]
    offsets = [offset, -offset]
    penalties = [-8.0, -8.0]
    # r^2 cannot exceed m_low*(1-m_high)/(m_high*(1-m_low)).
    # Two hand-chosen linear boundaries approximate its frequency dependence.
    for slope, threshold, penalty in [(0.1, 0.25, -20.0), (0.2, 0.33, -12.0)]:
        for sign in [1.0, -1.0]:
            rows.append(sign * row - slope * mean_row)
            offsets.append(sign * offset - slope * mean_offset - threshold)
            penalties.append(penalty)
    # Large target AF separation is suspicious mainly when the source AFs
    # were nearly equal; source pairs already in opposite phase are allowed.
    phase_row = np.zeros(len(features), dtype=float)
    phase_row[idx["abs_af_difference_target"]] = 1.0
    phase_row[idx["abs_af_difference_source"]] = -4.0
    rows.append(phase_row)
    offsets.append(-3.0)
    penalties.append(-0.5)
    W1 = np.stack(rows)
    b1 = np.array(offsets)
    W2 = np.zeros((len(classes), len(rows)), dtype=float)
    W2[positive] = penalties
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
