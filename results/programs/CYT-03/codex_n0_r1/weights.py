import numpy as np


def build(features, classes):
    """Compile a fixed BCR/FcR signaling score into one ReLU layer.

    All coefficients and thresholds below are hand-selected biological priors.
    The function uses only feature/class names; it never inspects cell data.
    """
    marker_weights = (
        ('pPlcg2', 1.35),
        ('pBtk', 0.95),
        ('pErk', 0.90),
        ('pS6', 0.75),
        ('pZap70', 0.45),
        ('pNFkB', 0.35),
        ('pSlp76', 0.25),
        ('pAkt', 0.25),
        ('pp38', 0.20),
        ('pSHP2', 0.10),
        ('pLat', 0.05),
    )
    expected = {name for name, _ in marker_weights}
    expected.update(('pStat1', 'pStat3', 'pStat5'))
    if len(features) != len(expected) or set(features) != expected:
        raise ValueError('Expected the 14 phosphoprotein features in TASK.md')
    if len(classes) != 2 or set(classes) != {'Reference', 'BCR-XL'}:
        raise ValueError('Expected Reference and BCR-XL classes')
    idx = {name: i for i, name in enumerate(features)}

    hidden_rows = []
    hidden_biases = []
    output_weights = []

    def ramp(terms, lower, upper, amplitude):
        # amplitude * clip((sum(terms[m] * x[m]) - lower)
        #                  / (upper - lower), 0, 1)
        # is exactly a difference of two ReLUs.
        row = np.zeros(len(features), dtype=np.float64)
        for marker, coefficient in terms.items():
            row[idx[marker]] = coefficient
        hidden_rows.extend((row.copy(), row.copy()))
        hidden_biases.extend((-lower, -upper))
        gain = amplitude / (upper - lower)
        output_weights.extend((gain, -gain))

    # A common, coarse response range avoids inventing marker-specific
    # baselines from the pooled quantiles. STAT channels remain neutral.
    for marker, amplitude in marker_weights:
        ramp({marker: 1.0}, 0.25, 3.50, amplitude)

    # Modest bonuses for elevated averages along related signaling branches.
    # These are graded pooled signals, not strict logical AND gates.
    ramp({'pBtk': 0.50, 'pPlcg2': 0.50}, 1.00, 3.50, 0.90)
    ramp({'pZap70': 0.40, 'pPlcg2': 0.40, 'pSlp76': 0.20},
         1.00, 3.50, 0.40)
    ramp({'pErk': 0.50, 'pS6': 0.50}, 1.00, 3.50, 0.70)
    ramp({'pBtk': 0.25, 'pPlcg2': 0.25, 'pErk': 0.25, 'pS6': 0.25},
         1.00, 3.50, 0.60)

    # Symmetric logits make the BCR-XL minus Reference contrast exactly the
    # hand-written score. The intercept affects the cutoff, not the AUROC.
    w1 = np.stack(hidden_rows)
    b1 = np.asarray(hidden_biases, dtype=np.float64)
    score_weights = np.asarray(output_weights, dtype=np.float64)
    w2 = np.zeros((2, len(score_weights)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    for label, sign in (('Reference', -0.5), ('BCR-XL', 0.5)):
        position = classes.index(label)
        w2[position] = sign * score_weights
        b[position] = sign * -0.90

    return {
        'W0': np.zeros((2, len(features)), dtype=np.float64),
        'b': b,
        'W1': w1,
        'b1': b1,
        'W2': w2,
    }
