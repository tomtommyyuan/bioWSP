import numpy as np


def build(features, classes):
    """Return a deterministic, hand-written linear nuclear atypia model.

    The benign logit is zero; the malignant logit is the centered score.
    Constants were chosen manually using morphology and TASK.md's scales.
    No records, fitted parameters, file access, or randomness are used here.
    """
    idx = {name: i for i, name in enumerate(features)}
    malignant = classes.index("malignant")
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)

    # (measurement, neutral anchor, meaningful increment, score increment)
    # Anchors are hand-chosen reference points, not estimated class means.
    # Use radius for size so area and perimeter do not count size repeatedly.
    # Concave-point inputs use their supplied fractional scale, not counts.
    terms = [
        ("radius_worst", 16.0, 4.0, 2.2),
        ("concave_points_worst", 0.120, 0.060, 1.4),
        ("concave_points_mean", 0.055, 0.035, 0.4),
        ("texture_worst", 26.0, 7.0, 0.6),
        ("texture_mean", 19.5, 5.0, 0.3),
        ("smoothness_worst", 0.140, 0.025, 0.5),
        ("radius_se", 0.400, 0.300, 0.45),
        ("fractal_dimension_worst", 0.085, 0.020, -0.35),
    ]
    for name, anchor, scale, strength in terms:
        coefficient = strength / scale
        W0[malignant, idx[name]] += coefficient
        b[malignant] -= coefficient * anchor
    return {"W0": W0, "b": b}
