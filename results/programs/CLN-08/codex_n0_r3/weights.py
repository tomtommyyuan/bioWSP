import numpy as np


# Relative priorities, selected from biological knowledge, never fitted.
# The antiviral panel spans multiple arms of the interferon response.
_ANTIVIRAL = (
    ('IFI27', 3.0),
    ('IFI44L', 3.0),
    ('IFI44', 2.0),
    ('RSAD2', 2.0),
    ('IFIT1', 2.0),
    ('IFIT2', 1.0),
    ('IFIT3', 2.0),
    ('ISG15', 2.0),
    ('MX1', 2.0),
    ('MX2', 1.0),
    ('OAS1', 2.0),
    ('OAS2', 1.0),
    ('OAS3', 1.0),
    ('OASL', 1.0),
    ('IFI6', 1.0),
    ('HERC5', 1.0),
    ('HERC6', 1.0),
    ('USP18', 1.0),
    ('DDX58', 1.0),
    ('IFIH1', 1.0),
    ('XAF1', 1.0),
    ('LY6E', 1.0),
)

# A smaller counterweight for neutrophil / antibacterial blood responses.
_BACTERIAL = (
    ('HK3', 2.0),
    ('S100A12', 2.0),
    ('OLFM4', 2.0),
    ('MMP8', 2.0),
    ('CD177', 1.0),
    ('LCN2', 1.0),
    ('RETN', 1.0),
    ('IL1R2', 1.0),
    ('CEACAM8', 1.0),
    ('LTF', 1.0),
)

_BACTERIAL_STRENGTH = 0.35
_CLIP = 2.5


def build(features, classes):
    """Build a fixed, bounded interferon-minus-antibacterial expression score.

    The logit difference is A - 0.35 * B, where A and B are weighted
    means of expression clipped to [-2.5, 2.5] within their panels.
    Missing genes are skipped and each remaining panel is renormalized.
    No patient values, files, randomness, or fitted parameters are used.
    """
    if len(classes) != 2 or set(classes) != {'bacterial', 'viral'}:
        raise ValueError('Expected the bacterial and viral classes.')
    class_index = {name: i for i, name in enumerate(classes)}
    gene_index = {name: i for i, name in enumerate(features)}
    coefficient = np.zeros(len(features), dtype=np.float64)

    for panel, strength in (
        (_ANTIVIRAL, 1.0),
        (_BACTERIAL, -_BACTERIAL_STRENGTH),
    ):
        available = [(gene_index[g], w) for g, w in panel if g in gene_index]
        total = sum(w for _, w in available)
        if total:
            for index, priority in available:
                coefficient[index] += strength * priority / total

    # Symmetric logits make logits[viral] - logits[bacterial] the score.
    direction = np.zeros(2, dtype=np.float64)
    direction[class_index['viral']] = 0.5
    direction[class_index['bacterial']] = -0.5
    result = {
        'W0': direction[:, None] * coefficient[None, :],
        'b': np.zeros(2, dtype=np.float64),
    }

    active = np.flatnonzero(coefficient)
    if not len(active):
        return result

    # clip(x, -c, c) = x - relu(x-c) + relu(-x-c).
    # Two hinges for each of 32 genes use the allowed 64 hidden units.
    hidden = 2 * len(active)
    W1 = np.zeros((hidden, len(features)), dtype=np.float64)
    b1 = np.full(hidden, -_CLIP, dtype=np.float64)
    W2 = np.zeros((2, hidden), dtype=np.float64)
    for k, index in enumerate(active):
        W1[2 * k, index] = 1.0
        W1[2 * k + 1, index] = -1.0
        W2[:, 2 * k] = -direction * coefficient[index]
        W2[:, 2 * k + 1] = direction * coefficient[index]

    result.update(W1=W1, b1=b1, W2=W2)
    return result
