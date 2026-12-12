import numpy as np


def build(features, classes):
    """Compile fixed histologic rules into a small, single-ReLU-layer model.

    All thresholds and effects below are hand specified in the units in TASK.md.
    There is no estimation, sampling, file access, or model fitting here.
    """
    feature_names = (
        "area_um2", "perimeter_um", "major_axis_um", "minor_axis_um",
        "eccentricity", "solidity", "circularity", "h_od_mean", "h_od_sd",
        "e_od_mean", "h_od_gradient", "dark_fraction", "dark_blobs",
        "dark_contrast", "ring_h_od_mean", "ring_e_od_mean",
    )
    class_names = ("epithelial", "lymphocyte", "neutrophil", "macrophage")
    if len(features) != len(feature_names) or set(features) != set(feature_names):
        raise ValueError("Expected the sixteen named nucleus measurements")
    if len(classes) != len(class_names) or set(classes) != set(class_names):
        raise ValueError("Expected the four named nucleus types")
    fi = {name: i for i, name in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    hidden_weights, hidden_biases, output_weights = [], [], []

    def ramp(coefficients, low, high, effects):
        """Add effects * clip((sum(coefficients*x)-low)/(high-low), 0, 1).

        clip(t, 0, 1) = relu(t) - relu(t - 1), requiring two hidden units.
        Effects are always written in the task's semantic class order, then
        placed into the requested output order by name.
        """
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in coefficients.items():
            row[fi[name]] = value / (high - low)
        effect = np.zeros(len(classes), dtype=np.float64)
        for name, value in zip(class_names, effects):
            effect[ci[name]] = value
        hidden_weights.extend((row, row.copy()))
        hidden_biases.extend((-low / (high - low), -low / (high - low) - 1.0))
        output_weights.extend((effect, -effect))

    # Effects in every tuple: epithelial, lymphocyte, neutrophil, macrophage.
    # Small dense lymphocytes are common; the other common class is a broad
    # epithelial default. Rare classes must accumulate affirmative evidence.
    intercepts = (0.35, -0.40, -1.80, -1.85)
    b = np.zeros(len(classes), dtype=np.float64)
    for name, value in zip(class_names, intercepts):
        b[ci[name]] = value

    # Size: the area transition corresponds roughly to diameters of 4-6 um
    # for small nuclei and 6-9.5 um for large ones. Axis cues are secondary.
    ramp({"area_um2": -1.0}, -30.0, -14.0, (0.0, 2.20, 0.0, -0.90))
    ramp({"area_um2": 1.0}, 28.0, 70.0, (0.80, -1.10, -0.65, 1.25))
    ramp({"area_um2": 1.0}, 85.0, 160.0, (0.25, -0.50, -1.30, 0.45))
    ramp({"minor_axis_um": 1.0}, 4.0, 7.0, (0.30, -0.85, 0.0, 0.55))
    ramp({"minor_axis_um": -1.0}, -3.8, -2.4, (0.0, 0.20, -0.30, -0.45))
    ramp({"major_axis_um": 1.0}, 7.0, 12.0, (0.10, -0.30, 0.0, 0.10))

    # Absolute stain is complemented by nuclear-to-ring contrast. Neither
    # can dominate the geometry; both saturate to limit hospital stain shifts.
    ramp({"h_od_mean": 1.0}, 0.40, 0.80, (-0.10, 0.90, 0.30, -0.80))
    ramp({"h_od_mean": -1.0}, -0.46, -0.16, (0.10, -0.15, -0.40, 1.30))
    ramp({"h_od_mean": 1.0, "ring_h_od_mean": -0.70},
         0.24, 0.58, (-0.10, 0.50, 0.20, 0.0))

    # SD and dark/light contrast describe much the same phenomenon, so they
    # share a modest, stain-adjusted cue rather than receiving large separate
    # weights. A uniformly dark lymphocyte has little excess heterogeneity.
    ramp({"h_od_sd": 0.50, "dark_contrast": 0.30, "h_od_mean": -0.25},
         0.04, 0.18, (0.05, -0.20, 0.70, 0.15))
    ramp({"dark_fraction": -1.0}, -0.48, -0.24, (0.0, -0.10, 0.15, 0.10))

    # Indentations and lobes are stronger neutrophil evidence than mere
    # elongation. The circularity cue allows for an ellipse's lower value.
    ramp({"solidity": -1.0}, -0.955, -0.880, (-0.30, -1.10, 2.65, 0.45))
    ramp({"circularity": -1.0, "eccentricity": -0.30},
         -1.05, -0.85, (-0.20, -0.35, 0.75, -0.35))
    ramp({"eccentricity": 1.0}, 0.70, 0.90, (0.25, -0.45, -0.20, 0.30))
    ramp({"dark_blobs": 1.0}, 1.0, 3.0, (-0.05, -0.30, 1.00, -0.30))
    # Deep concavity eventually counts against a simple reniform macrophage.
    ramp({"solidity": -1.0}, -0.915, -0.855, (0.0, 0.0, 0.15, -0.75))

    # A nuclear-rich ring supports epithelium. Pale cytoplasm with little
    # neighbouring nuclear stain supports macrophages, but ring measurements
    # can include stroma or glass, so their individual effects remain small.
    ramp({"ring_h_od_mean": 1.0}, 0.12, 0.40, (0.50, -0.15, 0.0, -0.35))
    ramp({"ring_h_od_mean": -1.0}, -0.19, -0.03, (0.0, 0.0, 0.0, 0.50))
    ramp({"h_od_mean": 0.40, "ring_h_od_mean": -1.0},
         0.01, 0.16, (0.0, 0.10, 0.10, 0.30))
    ramp({"ring_e_od_mean": -1.0}, -0.10, -0.01, (0.0, 0.0, 0.0, 0.15))

    # Joint neutrophil evidence: low solidity, separated dark components,
    # and strong dark/light contrast. This also admits a segmented nucleus
    # whose annotated outer envelope has smoothed out some indentations.
    # Score = (.95-solidity)/.05 + .45*(blobs-1) + 2*(contrast-.30).
    ramp({"solidity": -20.0, "dark_blobs": 0.45, "dark_contrast": 2.0},
         -17.05, -16.05, (0.0, 0.0, 1.00, -0.10))

    # Joint macrophage evidence: a large, pale, relatively isolated nucleus.
    # Score = (area-40)/50 + (.45-H)/.30 + (.15-ring_H)/.20.
    # An ordinary pale epithelial nucleus in a crowded nest gains little.
    ramp({"area_um2": 0.02, "h_od_mean": -10.0 / 3.0,
          "ring_h_od_mean": -5.0},
         -0.55, 0.65, (0.0, 0.0, 0.0, 0.90))

    # A second bounded cue supports a bean-shaped, pale nucleus. Very deep
    # lobulation still favours neutrophils through the larger shape weights.
    # Score = (.965-solidity)/.06 + (.45-H)/.35 + (area-35)/70.
    bean_offset = 0.965 / 0.06 + 0.45 / 0.35 - 35.0 / 70.0
    ramp({"solidity": -1.0 / 0.06, "h_od_mean": -1.0 / 0.35,
          "area_um2": 1.0 / 70.0},
         1.0 - bean_offset, 2.0 - bean_offset,
         (0.0, 0.0, 0.0, 0.55))

    # Perimeter is already represented through area and circularity. Raw
    # H-gradient and nuclear eosin are deliberately unused: their physical
    # interpretation across stain/scanner variation is less dependable.
    return {
        "W0": np.zeros((len(classes), len(features)), dtype=np.float64),
        "b": b,
        "W1": np.stack(hidden_weights),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": np.stack(output_weights, axis=1),
    }
