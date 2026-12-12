import numpy as np


def build(features, classes):
    """Hand-written H&E morphology rules; no data access or parameter fitting."""
    fi = {name: i for i, name in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    hidden, offsets, outputs = [], [], []

    def linear(cell, feature, weight, center):
        W0[ci[cell], fi[feature]] += weight
        b[ci[cell]] -= weight * center

    def hinge(cell, terms, offset, weight):
        row = np.zeros(len(features), dtype=np.float64)
        for feature, value in terms.items():
            row[fi[feature]] = value
        out = np.zeros(len(classes), dtype=np.float64)
        out[ci[cell]] = weight
        hidden.append(row)
        offsets.append(offset)
        outputs.append(out)

    # Epithelial is the reference score. Lymphocytes have small, compact,
    # dark nuclei, with little surrounding nuclear stain.
    linear('lymphocyte', 'area_um2', -0.10, 28.0)
    linear('lymphocyte', 'h_od_mean', 2.0, 0.50)
    linear('lymphocyte', 'eccentricity', -1.0, 0.65)
    linear('lymphocyte', 'solidity', 4.0, 0.95)
    linear('lymphocyte', 'dark_fraction', 1.0, 0.50)
    linear('lymphocyte', 'ring_h_od_mean', -1.0, 0.20)

    # Neutrophils: several dark chromatin masses, indented outline, coarse
    # chromatin. Very large outlines are less typical of a granulocyte.
    b[ci['neutrophil']] = -1.3
    linear('neutrophil', 'dark_blobs', 0.7, 1.0)
    linear('neutrophil', 'solidity', -15.0, 0.95)
    linear('neutrophil', 'dark_contrast', 6.0, 0.35)
    linear('neutrophil', 'h_od_mean', -1.0, 0.50)
    linear('neutrophil', 'dark_fraction', -2.0, 0.50)
    linear('neutrophil', 'ring_h_od_mean', -4.0, 0.18)
    hinge('neutrophil', {'area_um2': 1.0}, -30.0, -0.08)
    hinge('neutrophil', {'area_um2': -1.0}, 15.0, -0.12)
    hinge('neutrophil', {'dark_blobs': 1.0}, -3.0, -0.7)
    hinge('neutrophil', {'h_od_mean': -1.0}, 0.35, -6.0)
    hinge('neutrophil', {'eccentricity': 1.0}, -0.80, -4.0)
    # A few dark nucleoli in an otherwise pale nucleus are not nuclear lobes.
    hinge('neutrophil', {'dark_fraction': -1.0}, 0.35, -6.0)

    # Macrophages: larger, paler, often kidney-shaped nuclei, with eosin-
    # stained surrounding cytoplasm. Cap the rewards for extreme size/pallor.
    b[ci['macrophage']] = -2.5
    linear('macrophage', 'area_um2', 0.045, 40.0)
    linear('macrophage', 'h_od_mean', -3.5, 0.45)
    linear('macrophage', 'eccentricity', 1.5, 0.65)
    linear('macrophage', 'solidity', -8.0, 0.95)
    linear('macrophage', 'ring_e_od_mean', 2.0, 0.10)
    linear('macrophage', 'ring_h_od_mean', -3.0, 0.15)
    linear('macrophage', 'dark_contrast', 1.5, 0.30)
    hinge('macrophage', {'area_um2': 1.0}, -75.0, -0.04)
    hinge('macrophage', {'h_od_mean': -1.0}, 0.25, -3.0)

    return dict(W0=W0, b=b, W1=np.stack(hidden), b1=np.array(offsets),
                W2=np.stack(outputs, axis=1))
