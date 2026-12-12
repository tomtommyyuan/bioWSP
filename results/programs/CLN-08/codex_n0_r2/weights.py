"""A hand-specified, bounded interferon-versus-myeloid response score.

All constants are biological judgments. No measurements or fitted parameters
are used; build depends only on the supplied gene and class names.
"""

import numpy as np


# Relative weights within the antiviral module. The most emphasis is on
# established acute viral-response markers, with support from several arms
# of the type I interferon program.
ANTIVIRAL = (
    ("IFI27", 3.0),
    ("IFI44L", 3.0),
    ("RSAD2", 2.0),
    ("MX1", 2.0),
    ("IFI44", 1.5),
    ("IFI6", 1.0),
    ("IFIT1", 1.5),
    ("IFIT2", 1.0),
    ("IFIT3", 1.5),
    ("OAS1", 1.5),
    ("OAS2", 1.5),
    ("OAS3", 1.0),
    ("OASL", 1.25),
    ("ISG15", 1.5),
    ("USP18", 1.25),
    ("HERC5", 1.0),
    ("HERC6", 0.5),
    ("LY6E", 0.75),
    ("XAF1", 0.75),
    ("DDX58", 0.75),
    ("IFIH1", 0.75),
    ("RTP4", 0.75),
    ("UBE2L6", 0.75),
    ("TRIM22", 0.5),
)

# Bacterial infection often induces neutrophil activation, degranulation and
# emergency myelopoiesis. This evidence is secondary because severe viral
# infection can induce these responses too.
BACTERIAL = (
    ("HK3", 1.5),
    ("S100A12", 1.25),
    ("RETN", 1.25),
    ("MMP8", 1.0),
    ("IL1R2", 1.0),
    ("LCN2", 0.75),
    ("TNFAIP6", 0.75),
    ("G0S2", 0.5),
)

BACTERIAL_STRENGTH = 0.45
CLIP_LIMIT = 2.5


def build(features, classes):
    """Return weights whose viral-minus-bacterial logit is A - 0.45 B.

    A and B are weighted means of gene z-scores clipped to [-2.5, 2.5].
    Each module is normalized over its available genes. Missing modules
    contribute zero, and unlisted genes receive zero weight.
    """
    if len(classes) != 2 or set(classes) != {"bacterial", "viral"}:
        raise ValueError("Expected the bacterial and viral classes")

    idx = {name: i for i, name in enumerate(features)}
    viral = classes.index("viral")
    bacterial = classes.index("bacterial")
    selected = []
    for module, strength in (
        (ANTIVIRAL, 1.0),
        (BACTERIAL, -BACTERIAL_STRENGTH),
    ):
        present = [(idx[name], weight) for name, weight in module if name in idx]
        total = sum(weight for _, weight in present)
        if total:
            selected.extend((index, strength * weight / total)
                            for index, weight in present)

    result = {
        "W0": np.zeros((2, len(features)), dtype=np.float64),
        "b": np.zeros(2, dtype=np.float64),
    }
    if not selected:
        return result

    hidden = 2 * len(selected)
    W1 = np.zeros((hidden, len(features)), dtype=np.float64)
    b1 = np.zeros(hidden, dtype=np.float64)
    W2 = np.zeros((2, hidden), dtype=np.float64)

    # clip(x, -c, c) = relu(x + c) - relu(x - c) - c.
    # Symmetric class logits make their difference exactly the intended score.
    for j, (index, weight) in enumerate(selected):
        lower, upper = 2 * j, 2 * j + 1
        W1[lower, index] = W1[upper, index] = 1.0
        b1[lower], b1[upper] = CLIP_LIMIT, -CLIP_LIMIT
        W2[viral, lower], W2[viral, upper] = weight / 2, -weight / 2
        W2[bacterial, lower], W2[bacterial, upper] = -weight / 2, weight / 2
        result["b"][viral] -= CLIP_LIMIT * weight / 2
        result["b"][bacterial] += CLIP_LIMIT * weight / 2

    result.update(W1=W1, b1=b1, W2=W2)
    return result
