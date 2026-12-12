import numpy as np


def build(features, classes):
    """Hand-written H&E morphology scores; no learned parameters or data access."""
    fi = {name: i for i, name in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    w0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    bias = np.zeros(len(classes), dtype=np.float64)
    hidden, offsets, outputs = [], [], []

    def linear(feature, center, scale, scores):
        for name, value in scores.items():
            w0[ci[name], fi[feature]] += value / scale
            bias[ci[name]] -= value * center / scale

    def hinge(feature, threshold, direction, scores):
        row = np.zeros(len(features), dtype=np.float64)
        coefficients = feature if isinstance(feature, dict) else {feature: 1.0}
        for name, coefficient in coefficients.items():
            row[fi[name]] = direction * coefficient
        out = np.zeros(len(classes), dtype=np.float64)
        for name, value in scores.items():
            out[ci[name]] = value
        hidden.append(row)
        offsets.append(-direction * threshold)
        outputs.append(out)

    def ramp(feature, low, high, scores):
        # Saturated evidence: extreme staining or outline artifacts cannot
        # contribute arbitrarily large positive scores.
        hinge(feature, low, 1, {k: v / (high - low) for k, v in scores.items()})
        hinge(feature, high, 1, {k: -v / (high - low) for k, v in scores.items()})

    for name, value in dict(epithelial=1.2, lymphocyte=1.2,
                            neutrophil=-1.6, macrophage=-2.2).items():
        bias[ci[name]] = value

    # Epithelial nuclei: intermediate/large, sometimes elongated, often in
    # clusters. Isolated tiny nuclei and very large pale cells are less likely.
    linear('h_od_mean', 0.5, 0.25, {'epithelial': 0.25})
    # Dense lymphoid infiltrates also have dark neighbouring nuclei; limit
    # how far the ring can outweigh the nucleus's own morphology.
    ramp('ring_h_od_mean', 0.05, 0.35,
         {'epithelial': 0.9, 'lymphocyte': -0.66})
    bias[ci['epithelial']] -= 0.45
    bias[ci['lymphocyte']] += 0.33
    linear('eccentricity', 0.65, 0.2, {'epithelial': 0.4})
    hinge('area_um2', 28.0, -1, {'epithelial': -0.065})
    hinge('area_um2', 110.0, 1, {'epithelial': -0.005})
    hinge('h_od_mean', 0.25, -1, {'epithelial': -4.0})
    hinge('dark_fraction', 0.35, -1, {'epithelial': -3.5})

    # Lymphocytes: small, smooth, chromatin rich, with little cytoplasm.
    linear('h_od_mean', 0.5, 0.25, {'lymphocyte': 0.55})
    linear('dark_fraction', 0.5, 0.2, {'lymphocyte': 0.25})
    hinge('area_um2', 23.0, 1, {'lymphocyte': -0.09})
    hinge('area_um2', 8.0, -1, {'lymphocyte': -0.1})
    hinge('major_axis_um', 7.0, 1, {'lymphocyte': -0.2})
    hinge('eccentricity', 0.75, 1, {'lymphocyte': -3.0})
    hinge('solidity', 0.94, -1, {'lymphocyte': -15.0})

    # Neutrophils: several condensed chromatin lobes, an indented boundary,
    # and marked contrast between lobes and the lighter intervening material.
    hinge('area_um2', 25.0, -1, {'neutrophil': -0.08})
    hinge('area_um2', 80.0, 1, {'neutrophil': -0.04})
    # Otsu components are only a weak proxy for anatomical lobes: finely
    # textured epithelial chromatin can also split into several components.
    ramp('dark_blobs', 1.0, 2.0, {'neutrophil': 0.5})
    # Compare contrast with stain strength and fine spatial texture: large
    # condensed lobes should have more contrast per unit of texture gradient.
    ramp({'dark_contrast': 1.0, 'h_od_mean': -0.4,
          'h_od_gradient': -0.25},
         0.04, 0.4, {'neutrophil': 3.0})
    ramp('solidity', 0.86, 0.96, {'neutrophil': -3.0})
    bias[ci['neutrophil']] += 3.0
    ramp('circularity', 0.45, 0.9, {'neutrophil': -0.75})
    bias[ci['neutrophil']] += 0.75
    hinge('dark_fraction', 0.6, 1, {'neutrophil': -2.0})
    # A tiny dark nucleolus in an otherwise pale epithelial nucleus should
    # not by itself supply the appearance of a segmented granulocyte.
    hinge('dark_fraction', 0.35, -1, {'neutrophil': -6.0})
    hinge('eccentricity', 0.8, 1, {'neutrophil': -3.0})

    # Macrophage annotations can enclose abundant pale/foamy cytoplasm.
    # Size alone is insufficient: pale staining and a small dark fraction
    # supply additional evidence. Mild outline irregularity is supportive.
    hinge('area_um2', 40.0, -1, {'macrophage': -0.07})
    ramp('area_um2', 45.0, 130.0, {'macrophage': 3.0})
    ramp('h_od_mean', 0.2, 0.5, {'macrophage': -1.1})
    bias[ci['macrophage']] += 1.1
    ramp('dark_fraction', 0.2, 0.45, {'macrophage': -0.7})
    bias[ci['macrophage']] += 0.7
    ramp('solidity', 0.84, 0.94, {'macrophage': -0.7})
    bias[ci['macrophage']] += 0.7
    ramp('ring_h_od_mean', 0.05, 0.25, {'macrophage': -0.35})
    bias[ci['macrophage']] += 0.35
    hinge('h_od_mean', 0.65, 1, {'macrophage': -1.2})
    hinge('minor_axis_um', 7.0, -1, {'macrophage': -0.25})
    hinge('eccentricity', 0.8, 1, {'macrophage': -3.0})

    assert 1 <= len(hidden) <= 64
    return {'W0': w0, 'b': bias, 'W1': np.stack(hidden),
            'b1': np.asarray(offsets), 'W2': np.stack(outputs, axis=1)}
