import numpy as np


# Hand-written before dev evaluation, as one of six biological hypotheses.
# Dev feedback selected this candidate without changing its coefficients.
# Values are qualitative score contributions per training SD, not fitted
# effect sizes. Unlisted metabolites receive zero weight.
COEFFICIENTS = {
    # Inflammation and tumour/immune substrate consumption.
    "Histidine": -0.40,
    "Tryptophan": -0.35,
    "Glutamine": -0.25,
    # Proteolytic amino-acid release and impaired anabolic utilization can
    # exceed consumption, particularly with insulin resistance.
    "Alanine": 0.25,
    "Valine": 0.30,
    "Leucine": 0.30,
    "Isoleucine": 0.30,
    "Lysine": 0.15,
    "Tyrosine": 0.15,
    # Lower muscle mass together with muscle/myofibrillar breakdown.
    "Creatinine": -0.40,
    "Creatine": 0.35,
    "tau-Methylhistidine": 0.30,
    # Energy deficit, glycolytic/Cori-cycle flux, and insulin resistance.
    "3-Hydroxybutyrate": 0.20,
    "Acetone": 0.10,
    "Lactate": 0.25,
    "Glucose": 0.15,
}


def build(features, classes):
    """Return a deterministic, hand-written, outlier-limited metabolic score."""
    idx = {name: i for i, name in enumerate(features)}
    if len(idx) != 63 or len(features) != 63:
        raise ValueError("Expected 63 distinct metabolite names")
    if len(classes) != 2 or set(classes) != {"not_wasting", "wasting"}:
        raise ValueError("Unexpected class names")

    w = np.zeros(len(features), dtype=np.float64)
    for name, value in COEFFICIENTS.items():
        w[idx[name]] = value

    # Both logits represent half the signed score. The intercept is solely
    # the supplied training prevalence and has no effect on AUROC.
    direction = np.array(
        [0.5 if name == "wasting" else -0.5 for name in classes],
        dtype=np.float64,
    )
    W0 = np.outer(direction, w)
    b = direction * np.log(31.0 / 16.0)

    # w*x - w*relu(x-2.5) + w*relu(-x-2.5) = w*clip(x,-2.5,2.5).
    # Bounding individual contributions prevents one extreme concentration
    # from overwhelming the metabolic pattern. Sixteen markers, 32 units.
    active = np.flatnonzero(w)
    H = 2 * len(active)
    W1 = np.zeros((H, len(features)), dtype=np.float64)
    b1 = np.full(H, -2.5, dtype=np.float64)
    residual = np.zeros(H, dtype=np.float64)
    for j, i in enumerate(active):
        W1[2 * j, i] = 1.0
        W1[2 * j + 1, i] = -1.0
        residual[2 * j] = -w[i]
        residual[2 * j + 1] = w[i]
    W2 = np.outer(direction, residual)
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
