import numpy as np


def build(features, classes):
    """Construct a deterministic, entirely hand-written H&E morphology model.

    Each pair of hidden units implements clip((z - low) / (high - low),
    0, 1), where z is an affine combination of named raw measurements.
    The constants express morphological judgments, not fitted statistics.
    """
    expected_features = {
        "area_um2", "perimeter_um", "major_axis_um", "minor_axis_um",
        "eccentricity", "solidity", "circularity", "h_od_mean", "h_od_sd",
        "e_od_mean", "h_od_gradient", "dark_fraction", "dark_blobs",
        "dark_contrast", "ring_h_od_mean", "ring_e_od_mean",
    }
    expected_classes = {"epithelial", "lymphocyte", "neutrophil", "macrophage"}
    if len(features) != 16 or set(features) != expected_features:
        raise ValueError("Expected the 16 named nucleus measurements")
    if len(classes) != 4 or set(classes) != expected_classes:
        raise ValueError("Expected the four named nucleus types")

    feature_index = {name: i for i, name in enumerate(features)}
    class_index = {name: i for i, name in enumerate(classes)}
    canonical_classes = ("epithelial", "lymphocyte", "neutrophil", "macrophage")
    hidden_rows, hidden_biases, output_columns = [], [], []

    def ramp(coefficients, low, high, effects, offset=0.0):
        """Add bounded evidence; descending endpoints reverse a cue."""
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in coefficients.items():
            row[feature_index[name]] = coefficient / (high - low)
        intercept = (offset - low) / (high - low)
        column = np.zeros(len(classes), dtype=np.float64)
        for name, effect in zip(canonical_classes, effects):
            column[class_index[name]] = effect
        hidden_rows.extend((row, row.copy()))
        hidden_biases.extend((intercept, intercept - 1.0))
        output_columns.extend((column, -column))

    # Effects below are always (epithelial, lymphocyte, neutrophil, macrophage).
    # Small lymphocyte nuclei versus the broader epithelial size range.
    # The area intervals roughly span equivalent diameters 4-7 and 7-10 um.
    ramp({"area_um2": 1.0}, 12.0, 36.0, (1.30, -2.20, 0.35, 0.0))
    ramp({"area_um2": 1.0}, 36.0, 80.0, (0.70, -1.30, -0.80, 0.0))
    ramp({"area_um2": 1.0}, 90.0, 160.0, (0.15, -0.25, -0.80, 0.15))

    # Macrophages need size as well as pallor. A pale tiny nucleus alone
    # must not supply enough evidence. Very large outlines may include some
    # of the abundant cytoplasm, since annotation boundaries are uncorrected.
    ramp({"area_um2": 1.0}, 28.0, 72.0, (0.0, 0.0, 0.0, 1.65))
    ramp({"area_um2": 1.0}, 34.0, 20.0, (0.0, 0.0, 0.0, -1.80))
    ramp({"area_um2": 1.0}, 18.0, 10.0, (0.0, 0.0, -0.45, -0.25))

    # Axes and eccentricity have secondary weights: they overlap with area.
    ramp({"minor_axis_um": 1.0}, 4.2, 7.2, (0.25, -0.60, -0.30, 0.30))
    ramp({"minor_axis_um": 1.0}, 3.8, 2.5, (-0.05, 0.05, -0.10, -0.30))
    ramp({"major_axis_um": 1.0}, 9.0, 15.0, (0.20, -0.40, -0.25, 0.15))
    ramp({"eccentricity": 1.0}, 0.72, 0.91, (0.25, -0.50, -0.35, 0.25))
    ramp({"eccentricity": 1.0}, 0.60, 0.30, (0.0, 0.15, 0.0, -0.10))

    # Ordinary digitized outlines already have solidity below one. Count
    # appreciable indentations, with a second capped cue for deeper lobes.
    # Circularity gets little weight because a smooth ellipse also lowers it.
    ramp({"solidity": 1.0}, 0.952, 0.905, (-0.12, -0.30, 1.25, 0.22))
    ramp({"solidity": 1.0}, 0.905, 0.840, (-0.15, -0.30, 0.70, 0.10))
    ramp({"circularity": 1.0}, 0.86, 0.70, (-0.08, -0.18, 0.25, 0.08))

    # Otsu blobs are chromatin components, not a direct lobe count. Multiple
    # components support neutrophils but cannot provide unlimited evidence.
    ramp({"dark_blobs": 1.0}, 1.0, 3.0, (0.05, -0.30, 1.15, -0.10))
    ramp({"dark_blobs": 1.0}, 3.0, 4.0, (0.10, 0.0, 0.10, 0.0))

    # Average the two overlapping contrast measurements, then discount
    # overall H intensity. This favors coarse, heterogeneous chromatin over
    # a uniformly dark nucleus and moderates simple stain-strength effects.
    ramp({"dark_contrast": 0.50, "h_od_sd": 0.85, "h_od_mean": -0.60},
         -0.02, 0.24, (0.10, -0.40, 0.75, -0.30))
    ramp({"h_od_gradient": 1.0, "h_od_mean": -0.65},
         0.08, 0.36, (0.05, -0.08, 0.18, -0.08))

    # Condensed lymphocyte/neutrophil chromatin versus pale macrophage nuclei.
    # Pallor by itself is insufficient: pale epithelial nuclei are common.
    ramp({"h_od_mean": 1.0}, 0.38, 0.80, (0.0, 0.75, 0.40, -0.55))
    ramp({"h_od_mean": 1.0}, 0.45, 0.20, (0.10, -0.65, -0.55, 2.15))
    ramp({"h_od_mean": 1.0}, 0.26, 0.12, (0.05, -0.20, -0.10, 0.25))
    ramp({"h_od_mean": 1.0, "ring_h_od_mean": -0.65,
          "ring_e_od_mean": -0.20},
         0.20, 0.65, (0.0, 0.40, 0.10, -0.15))

    # Weak contextual evidence only: the ring is not a cytoplasm mask.
    ramp({"ring_h_od_mean": 1.0}, 0.10, 0.40, (0.30, 0.08, -0.10, -0.50))
    ramp({"ring_e_od_mean": 1.0}, 0.08, 0.24, (0.10, -0.05, 0.05, -0.05))
    ramp({"e_od_mean": 1.0, "ring_e_od_mean": -0.50},
         0.05, 0.16, (0.03, -0.10, -0.03, 0.10))

    # Otsu's threshold is local to each nucleus: dark_fraction is not an
    # absolute stain measurement. Give sparse dark islands only a small role.
    ramp({"dark_fraction": 1.0}, 0.43, 0.23, (0.03, -0.08, 0.08, 0.03))

    # An elongated, indented (potentially reniform) outline mildly supports
    # macrophages. Its staining and size must still overcome the other scores.
    # z = (eccentricity - .65)/.25 + (.950 - solidity)/.040.
    ramp({"eccentricity": 4.0, "solidity": -25.0},
         0.20, 1.20, (0.0, 0.0, 0.0, 0.45), offset=21.15)
    ramp({"eccentricity": 1.0}, 0.88, 0.97, (0.05, -0.10, -0.10, -0.35))

    # These are score offsets, not estimated log class prevalences. The rare
    # types need affirmative evidence without inheriting the full imbalance.
    intercepts = {"epithelial": 0.0, "lymphocyte": 2.10,
                  "neutrophil": -0.65, "macrophage": -0.85}
    return {
        "W0": np.zeros((len(classes), len(features)), dtype=np.float64),
        "b": np.array([intercepts[name] for name in classes], dtype=np.float64),
        "W1": np.stack(hidden_rows),
        "b1": np.array(hidden_biases, dtype=np.float64),
        "W2": np.stack(output_columns, axis=1),
    }
