import numpy as np


def build(features, classes):
    """Hand-written promoter-focused model with a partner-activity mismatch penalty."""
    idx = {name: i for i, name in enumerate(features)}
    detected = classes.index('detected')
    W0 = np.zeros((len(classes), len(features)), dtype=float)
    b = np.zeros(len(classes), dtype=float)
    W0[detected, idx['log10_distance']] = -1.5
    W0[detected, idx['bait_h3k4me1_present']] = 0.50
    W0[detected, idx['bait_h3k27ac_present']] = 1.40
    b[detected] = -3.2
    rows, biases, outputs = [], [], []

    def hinge(name, sign, offset, weight):
        row = np.zeros(len(features), dtype=float)
        row[idx[name]] = sign
        rows.append(row)
        biases.append(offset)
        outputs.append(weight)

    def clipped(name, weight, low, high):
        # clip(x, low, high) = low + relu(x-low) - relu(x-high).
        b[detected] += weight * low
        hinge(name, 1.0, -low, weight)
        hinge(name, 1.0, -high, -weight)

    hinge('log10_distance', -1.0, -1.5, -1.125)
    clipped('other_end_enhancer_fraction', 0.15, -0.85, 1.5)
    clipped('other_end_h3k4me1_fraction', 0.10, -2.0, 1.0)
    clipped('other_end_h3k4me1_signal', 0.25, -2.5, 2.0)
    clipped('other_end_h3k27ac_signal', 0.45, -1.7, 2.5)
    clipped('bait_h3k4me1_fraction', 0.20, -1.1, 1.5)
    clipped('bait_h3k27ac_fraction', 0.25, -0.5, 2.0)
    clipped('bait_h3k4me1_signal', 0.30, -2.5, 2.5)
    clipped('bait_h3k27ac_signal', 0.90, -2.5, 2.5)
    difference = np.zeros(len(features), dtype=float)
    for name, value in {
        'other_end_h3k4me1_signal': 0.40,
        'other_end_h3k27ac_signal': 0.60,
        'bait_h3k4me1_signal': -0.25,
        'bait_h3k27ac_signal': -0.75,
        'bait_h3k4me1_present': -0.25,
        'bait_h3k27ac_present': -0.75,
    }.items():
        difference[idx[name]] = value
    # Allow a moderate mismatch; penalize only strongly unequal activities.
    rows.extend([difference, -difference])
    biases.extend([0.5 - 0.75, -0.5 - 0.75])
    outputs.extend([-0.35, -0.35])
    W2 = np.zeros((len(classes), len(rows)), dtype=float)
    W2[detected] = outputs
    return {'W0': W0, 'b': b, 'W1': np.array(rows),
            'b1': np.array(biases), 'W2': W2}
