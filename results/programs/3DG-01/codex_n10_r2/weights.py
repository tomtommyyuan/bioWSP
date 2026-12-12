import numpy as np


def build(features, classes):
    """Hand-set loop-extrusion and loop-detection priors; no fitting or I/O."""
    idx = {name: i for i, name in enumerate(features)}
    called = classes.index('called_loop')
    n = len(features)
    W0 = np.zeros((len(classes), n), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    hidden, offsets, outputs = [], [], []

    def linear(name, weight, center=0.0):
        W0[called, idx[name]] += weight
        b[called] -= weight * center

    def hinge(terms, offset, weight):
        row = np.zeros(n, dtype=np.float64)
        for name, value in terms.items():
            row[idx[name]] = value
        hidden.append(row)
        offsets.append(offset)
        outputs.append(weight)

    b[called] = -6.5

    # Contacts and successful extrusion to a particular partner decline with span.
    # Very close anchors are less likely to be resolved as a published loop.
    linear('log10_distance_bp', -2.0, 5.3)
    hinge({'log10_distance_bp': -1.0}, 5.0, -8.0)
    # Finite cohesin residence time makes very long successful spans rarer.
    hinge({'log10_distance_bp': 1.0}, -5.5, -3.0)

    # Both barriers must be occupied. The weaker anchor gets extra emphasis.
    for side in ('left', 'right'):
        linear('occupancy_' + side, 0.35, 4.8)
        hinge({'occupancy_' + side: 1.0}, -5.7, -0.25)
    linear('occupancy_min', 1.9, 4.2)
    hinge({'occupancy_min': 1.0}, -5.5, -1.3)

    # Motif affinity adds modest evidence beyond measured CTCF occupancy.
    for name, weight in (('motif_bits_left', 0.035),
                         ('motif_bits_right', 0.035),
                         ('motif_bits_min', 0.06)):
        hinge({name: 1.0}, -12.0, weight)
        hinge({name: 1.0}, -20.0, -weight)

    # Known inward-facing motifs favor arrest of the same extruding cohesin.
    # Suppress directional evidence from absent or strand-tied motif matches.
    for side, inward_sign in (('left', 1.0), ('right', -1.0)):
        orientation = 'motif_orientation_' + side
        absent = 'motif_absent_' + side
        tied = 'motif_orientation_tied_' + side
        hinge({orientation: inward_sign, absent: -1.0, tied: -1.0}, 0.0, 0.3)
        hinge({orientation: -inward_sign, absent: -1.0, tied: -1.0}, 0.0, -0.3)
        linear(absent, 0.4)
        linear(tied, 0.4)

    hinge({'convergent_orientation': 1.0,
           'motif_absent_left': -1.0, 'motif_absent_right': -1.0,
           'motif_orientation_tied_left': -1.0,
           'motif_orientation_tied_right': -1.0}, 0.0, 3.0)

    # An unobserved direction can still be compatible with convergence.
    # Give partial credit when the other anchor is confidently inward-facing.
    for missing, known, sign in (('left', 'right', -1.0),
                                 ('right', 'left', 1.0)):
        hinge({'motif_absent_' + missing: 1.0,
               'motif_orientation_tied_' + missing: 1.0,
               'motif_orientation_' + known: sign,
               'motif_absent_' + known: -1.0,
               'motif_orientation_tied_' + known: -1.0}, -1.0, 1.8)

    hinge({'motif_absent_left': 1.0, 'motif_absent_right': 1.0,
           'motif_orientation_tied_left': 1.0,
           'motif_orientation_tied_right': 1.0}, -1.0, 0.6)

    W2 = np.zeros((len(classes), len(hidden)), dtype=np.float64)
    W2[called] = outputs
    return {'W0': W0, 'b': b, 'W1': np.asarray(hidden),
            'b1': np.asarray(offsets), 'W2': W2}
