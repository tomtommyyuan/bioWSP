import numpy as np


def build(features, classes):
    """Compile fixed, hand-written H&E morphology rules into a ReLU model.

    All thresholds and score increments below are chosen by hand. There is
    no estimation, training, randomness, file access, or external state.
    """
    class_order = ("epithelial", "lymphocyte", "neutrophil", "macrophage")
    feature_order = (
        "area_um2", "perimeter_um", "major_axis_um", "minor_axis_um",
        "eccentricity", "solidity", "circularity", "h_od_mean", "h_od_sd",
        "e_od_mean", "h_od_gradient", "dark_fraction", "dark_blobs",
        "dark_contrast", "ring_h_od_mean", "ring_e_od_mean",
    )
    if len(features) != len(feature_order) or set(features) != set(feature_order):
        raise ValueError("Expected the 16 nucleus measurements from features.txt")
    if len(classes) != 4 or set(classes) != set(class_order):
        raise ValueError("Expected the four cell types from classes.txt")

    idx = {name: i for i, name in enumerate(features)}
    class_indices = [class_order.index(name) for name in classes]
    hidden_rows, hidden_biases, output_columns = [], [], []

    def ramp(coefficients, lower, upper, effects, offset=0.0):
        """Add effects * clip((coefficients @ x + offset - lower)/width, 0, 1).

        Each bounded ramp is exactly a difference of two ReLUs, so even the
        joint rules use only the permitted single hidden layer. Effects are
        listed in epithelial, lymphocyte, neutrophil, macrophage order.
        """
        if isinstance(coefficients, str):
            coefficients = {coefficients: 1.0}
        width = upper - lower
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in coefficients.items():
            row[idx[name]] = coefficient / width
        effect = np.asarray(effects, dtype=np.float64)[class_indices]
        hidden_rows.extend((row, row.copy()))
        hidden_biases.extend(((offset - lower) / width, (offset - upper) / width))
        output_columns.extend((effect, -effect))

    # Size: small sectioned lymphocyte nuclei; broader epithelial nuclei;
    # macrophages usually require substantially more area. Independent weak
    # axis cues help distinguish a long narrow nucleus from a broad one.
    ramp("area_um2", 16.0, 34.0, (0.80, -2.00, 0.40, 0.40))
    ramp("area_um2", 34.0, 70.0, (0.30, -2.00, -0.60, 2.00))
    ramp("area_um2", 75.0, 140.0, (0.10, -0.50, -1.80, 0.80))
    ramp({"area_um2": -1.0}, -16.0, -7.0, (-0.30, 0.15, -1.60, -1.50))
    ramp({"area_um2": -1.0}, -35.0, -18.0, (0.0, 0.0, 0.0, -1.10))
    ramp("minor_axis_um", 4.0, 6.0, (0.30, -0.65, 0.10, 0.40))
    ramp("major_axis_um", 10.0, 18.0, (0.20, -0.40, -0.30, 0.10))

    # Elongation by itself is common in epithelial nuclei. Concavity and
    # several substantial dark components together are stronger evidence
    # for a segmented neutrophil; a kidney-shaped macrophage can be indented.
    ramp("eccentricity", 0.70, 0.90, (0.55, -0.60, -0.10, 0.10))
    ramp({"circularity": -1.0}, -0.90, -0.70, (0.35, -0.60, 0.25, 0.25))
    ramp({"solidity": -1.0}, -0.951, -0.896, (-0.10, -0.40, 1.60, 0.30))
    ramp("dark_blobs", 1.0, 3.0, (0.05, -0.35, 1.60, 0.05))
    ramp("dark_blobs", 4.0, 6.0, (0.20, -0.10, -0.50, 0.20))
    # Joint lobation index = (0.950-solidity)/0.040 + (dark_blobs-1)/2.
    ramp(
        {"solidity": -1.0 / 0.040, "dark_blobs": 0.50},
        0.50, 1.50, (0.0, -0.15, 0.85, 0.0),
        offset=0.950 / 0.040 - 0.50,
    )

    # Dense chromatin favors lymphocytes and neutrophils. Pale chromatin
    # supports macrophages, but cannot overcome a very small outline.
    # Absolute staining has limited influence because slides vary in stain.
    ramp("h_od_mean", 0.30, 0.75, (-0.25, 1.30, 0.70, -1.10))
    ramp({"h_od_mean": -1.0}, -0.35, -0.10, (0.10, -0.60, -0.50, 0.60))
    ramp(
        {"h_od_mean": 1.0, "ring_h_od_mean": -1.0},
        0.15, 0.55, (0.0, 0.70, 0.45, -0.20),
    )

    # Chromatin heterogeneity relative to stain amount, without dividing by
    # a possibly near-zero OD. Dark contrast and SD describe related cues,
    # so they contribute through one bounded index rather than full votes.
    ramp(
        {"dark_contrast": 0.60, "h_od_sd": 1.0, "h_od_mean": -0.70},
        -0.04, 0.18, (0.15, -0.40, 0.65, 0.05),
    )
    # Otsu's threshold is local to each nucleus: this is only a weak cue
    # about chromatin occupancy, not a measurement of absolute darkness.
    ramp("dark_fraction", 0.35, 0.65, (-0.05, 0.35, 0.05, -0.15))

    # The ring can contain cytoplasm, neighbours, stroma, or glass. Its
    # effects are deliberately weaker than the nuclear morphology effects.
    ramp("ring_h_od_mean", 0.10, 0.35, (0.45, 0.0, -0.15, -0.60))
    ramp("ring_e_od_mean", 0.04, 0.16, (0.15, -0.05, 0.10, -0.25))
    ramp(
        {"e_od_mean": 1.0, "h_od_mean": -0.20},
        -0.06, 0.10, (0.10, -0.15, -0.10, 0.20),
    )

    # Additional macrophage evidence from the combination of broad area,
    # pale nuclear chromatin, and a lightly stained neighbourhood:
    # (area-45)/40 + (0.48-H)/0.30 + (0.15-ring_H)/0.25.
    # This is a soft combination, not a requirement that all three hold.
    ramp(
        {"area_um2": 1.0 / 40.0, "h_od_mean": -1.0 / 0.30,
         "ring_h_od_mean": -1.0 / 0.25},
        0.70, 1.70, (0.0, 0.0, 0.0, 1.40),
        offset=-45.0 / 40.0 + 0.48 / 0.30 + 0.15 / 0.25,
    )

    # These are evidence thresholds, not fitted log class frequencies.
    # Rare classes need positive evidence, but are not suppressed by their
    # roughly 2% frequencies, because the objective gives each class weight.
    bias = np.asarray((0.35, 1.50, -1.50, -1.15), dtype=np.float64)
    return {
        "W0": np.zeros((len(classes), len(features)), dtype=np.float64),
        "b": bias[class_indices],
        "W1": np.asarray(hidden_rows, dtype=np.float64),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": np.column_stack(output_columns),
    }
