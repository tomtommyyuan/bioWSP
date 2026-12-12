"""A hand-specified, bounded interferon-versus-antibacterial blood signature.

All constants are biological design choices, with no estimation from samples.
The hidden layer implements clipping, not a learned representation.
"""

import numpy as np


# Larger weights emphasize characteristic antiviral effectors. Multiple members
# of the IFIT/OAS families contribute to a consensus rather than standing alone.
# The last eight genes have smaller weights because they also reflect broader
# interferon signaling or differences in leukocyte composition.
ANTIVIRAL = (
    ("IFI27", 2.0),
    ("IFI44L", 2.0),
    ("RSAD2", 2.0),
    ("MX1", 2.0),
    ("IFI44", 1.0),
    ("IFIT1", 1.0),
    ("IFIT2", 1.0),
    ("IFIT3", 1.0),
    ("ISG15", 1.0),
    ("OAS1", 1.0),
    ("OAS2", 1.0),
    ("OAS3", 1.0),
    ("OASL", 1.0),
    ("IFI6", 1.0),
    ("HERC5", 1.0),
    ("USP18", 1.0),
    ("DDX58", 0.5),
    ("IFIH1", 0.5),
    ("SIGLEC1", 0.5),
    ("XAF1", 0.5),
    ("TRIM22", 0.5),
    ("RTP4", 0.5),
    ("LY6E", 0.5),
    ("IFITM3", 0.5),
)

# These genes describe complementary aspects of an acute myeloid response:
# glycolysis, inflammatory/calgranulin signaling, and neutrophil granules.
# HP is a broad acute-phase marker; OLFM4 also varies with neutrophil subsets.
ANTIBACTERIAL = (
    ("HK3", 1.0),
    ("S100A12", 1.0),
    ("RETN", 1.0),
    ("MMP8", 1.0),
    ("LCN2", 1.0),
    ("IL1R2", 1.0),
    ("OLFM4", 0.5),
    ("HP", 0.5),
)

ANTIBACTERIAL_STRENGTH = 0.6
CLIP_LIMIT = 3.0


def build(features, classes):
    """Return weights whose viral-minus-bacterial score is A - 0.6 * B.

    A and B are separately normalized, weighted means of gene-wise clipped
    standardized signals. Missing genes are omitted from their panel's mean;
    an entirely missing panel contributes zero. No files or samples are read.
    """
    if len(classes) != 2 or set(classes) != {"bacterial", "viral"}:
        raise ValueError("Expected exactly the bacterial and viral classes")

    index = {gene: position for position, gene in enumerate(features)}
    viral = classes.index("viral")
    bacterial = classes.index("bacterial")
    terms = []
    for panel, strength in (
        (ANTIVIRAL, 1.0),
        (ANTIBACTERIAL, -ANTIBACTERIAL_STRENGTH),
    ):
        present = [(index[gene], weight) for gene, weight in panel if gene in index]
        total = sum(weight for _, weight in present)
        if total:
            terms.extend((position, strength * weight / total)
                         for position, weight in present)

    w0 = np.zeros((2, len(features)), dtype=np.float64)
    bias = np.zeros(2, dtype=np.float64)
    result = {"W0": w0, "b": bias}
    if not terms:
        return result

    # 32 genes at most, with two hinges per gene: H <= 64.
    hidden_size = 2 * len(terms)
    w1 = np.zeros((hidden_size, len(features)), dtype=np.float64)
    b1 = np.full(hidden_size, -CLIP_LIMIT, dtype=np.float64)
    w2 = np.zeros((2, hidden_size), dtype=np.float64)
    for term, (position, coefficient) in enumerate(terms):
        upper, lower = 2 * term, 2 * term + 1
        w1[upper, position] = 1.0
        w1[lower, position] = -1.0
        # clip(x, -c, c) = x - relu(x-c) + relu(-x-c).
        # Symmetric logits make their difference exactly the desired score.
        for row, direction in ((viral, 0.5), (bacterial, -0.5)):
            signed = direction * coefficient
            w0[row, position] += signed
            w2[row, upper] = -signed
            w2[row, lower] = signed

    result.update({"W1": w1, "b1": b1, "W2": w2})
    return result
