import numpy as np


def build(features, classes):
    """A hand-written H&E morphology score; no learned parameters."""
    fi = {name: i for i, name in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    w0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    hidden, offsets, outgoing = [], [], []

    def linear(cell, feature, weight, center=0.0, scale=1.0):
        row = ci[cell]
        w0[row, fi[feature]] += weight / scale
        b[row] -= weight * center / scale

    def hinge(cell, feature, weight, center=0.0, scale=1.0):
        row = np.zeros(len(features))
        row[fi[feature]] = 1.0 / scale
        out = np.zeros(len(classes))
        out[ci[cell]] = weight
        hidden.append(row)
        offsets.append(-center / scale)
        outgoing.append(out)

    def clipped(cell, feature, weight, center, scale, low, high):
        # weight * clip((x - center) / scale, low, high)
        b[ci[cell]] += weight * low
        hinge(cell, feature, weight, center + scale * low, scale)
        hinge(cell, feature, -weight, center + scale * high, scale)

    def affine_hinge(cell, coefficients, offset, weight):
        row = np.zeros(len(features))
        for feature, coefficient in coefficients.items():
            row[fi[feature]] = coefficient
        out = np.zeros(len(classes))
        out[ci[cell]] = weight
        hidden.append(row)
        offsets.append(offset)
        outgoing.append(out)

    # Epithelial is the reference score: a medium/large nucleus without the
    # specific compact, segmented, or large pale histiocytic phenotype.
    lymph = 'lymphocyte'
    b[ci[lymph]] = -0.15
    linear(lymph, 'area_um2', -0.90, 25.0, 15.0)
    linear(lymph, 'major_axis_um', -0.70, 6.8, 3.0)
    linear(lymph, 'h_od_mean', 0.50, 0.51, 0.25)
    linear(lymph, 'ring_h_od_mean', -0.20, 0.19, 0.15)
    linear(lymph, 'circularity', 0.25, 0.92, 0.12)
    linear(lymph, 'solidity', 0.20, 0.958, 0.04)
    linear(lymph, 'dark_fraction', 0.20, 0.48, 0.18)

    # A neutrophil outline can surround the pale spaces between its lobes.
    # Coarse, sparse dark chromatin in a moderate-sized mask matters more
    # than indentations in the outer contour or disconnected Otsu blobs.
    neut = 'neutrophil'
    b[ci[neut]] = -1.65
    clipped(neut, 'area_um2', 0.40, 35.0, 35.0, -1.0, 1.5)
    clipped(neut, 'minor_axis_um', 0.25, 6.0, 3.0, -1.0, 1.0)
    clipped(neut, 'dark_blobs', 0.20, 1.0, 1.0, 0.0, 3.0)
    clipped(neut, 'solidity', 0.30, 0.95, -0.04, 0.0, 2.0)
    clipped(neut, 'dark_fraction', 1.00, 0.48, -0.18, -1.5, 1.5)
    clipped(neut, 'dark_contrast', 1.20, 0.40, 0.25, -1.5, 2.0)
    clipped(neut, 'h_od_mean', 1.00, 0.50, -0.25, -2.0, 1.0)
    clipped(neut, 'e_od_mean', 0.30, 0.10, 0.10, -1.0, 1.5)
    clipped(neut, 'ring_h_od_mean', 0.30, 0.20, -0.15, -1.0, 1.0)
    hinge(neut, 'area_um2', -1.20, 80.0, 40.0)
    hinge(neut, 'eccentricity', -0.40, 0.85, 0.10)
    # With a representative dark fraction of 0.35, mean + 0.65*contrast
    # approximates the dark compartment's OD. Segmented neutrophil lobes
    # should retain appreciable dark staining inside the pale outline.
    affine_hinge(neut, {'h_od_mean': -1.0, 'dark_contrast': -0.65},
                 0.60, -8.0)
    # The complementary light compartment should remain relatively pale.
    affine_hinge(neut, {'h_od_mean': 1.0, 'dark_contrast': -0.35},
                 -0.30, -5.0)
    # Large chromatin lobes can give strong OD contrast with less fine
    # spatial texture. A one-micrometre scale makes the units comparable.
    # This adds 0.4 * clip((contrast - 1 um * gradient) / 0.25, -1, 1).
    b[ci[neut]] -= 0.40
    affine_hinge(neut, {'dark_contrast': 1.0, 'h_od_gradient': -1.0},
                 0.25, 1.60)
    affine_hinge(neut, {'dark_contrast': 1.0, 'h_od_gradient': -1.0},
                 -0.25, -1.60)

    # Macrophages: broad, relatively pale nuclei, sometimes with an indented
    # outline and a lightly haematoxylin-stained immediate environment.
    macro = 'macrophage'
    b[ci[macro]] = -3.00
    clipped(macro, 'area_um2', 1.10, 40.0, 40.0, -1.0, 3.0)
    clipped(macro, 'minor_axis_um', 0.50, 6.0, 3.0, -1.0, 3.0)
    clipped(macro, 'h_od_mean', 1.30, 0.45, -0.25, -2.0, 1.5)
    clipped(macro, 'ring_h_od_mean', 0.50, 0.18, -0.15, -2.0, 1.0)
    clipped(macro, 'dark_fraction', 0.35, 0.48, -0.18, -1.0, 1.5)
    clipped(macro, 'solidity', 0.25, 0.94, -0.04, 0.0, 2.0)
    clipped(macro, 'dark_blobs', -0.30, 2.0, 1.0, 0.0, 2.0)
    hinge(macro, 'eccentricity', -0.60, 0.85, 0.10)

    return {'W0': w0, 'b': b, 'W1': np.asarray(hidden),
            'b1': np.asarray(offsets), 'W2': np.asarray(outgoing).T}
