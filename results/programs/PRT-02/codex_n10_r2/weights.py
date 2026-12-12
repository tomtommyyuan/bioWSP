"""Hand-specified nitrogen collision cross sections for tryptic peptide ions."""

import numpy as np


def build(features, classes):
    """Construct a deterministic, untrained, piecewise-linear physical prior."""
    idx = {name: i for i, name in enumerate(features)}
    w0 = np.zeros((1, len(features)), dtype=float)
    bias = np.zeros(1, dtype=float)
    rows, offsets, outputs = [], [], []

    # A coarse-grained sphere with an effective density of 1.0 g/cm^3
    # represents voids/asphericity. A 3 A effective collision radius includes
    # the finite nitrogen radius and attractive long-range scattering.
    # 0.602214076 converts Da/(g/cm^3) into cubic angstroms.
    masses = np.array([500., 750., 1000., 1250., 1500., 1750., 2000.,
                       2500., 3000., 3500., 4500., 6000., 10500.])
    radius = (3. * masses / (4. * np.pi * 1.0 * 0.602214076)) ** (1. / 3.)
    areas = np.pi * (radius + 3.) ** 2
    slopes = np.diff(areas) / np.diff(masses)
    w0[0, idx['mass']] = slopes[0]
    bias[0] = areas[0] - slopes[0] * masses[0]
    for j in range(1, len(masses) - 1):
        row = np.zeros(len(features))
        row[idx['mass']] = 1.
        rows.append(row)
        offsets.append(-masses[j])
        outputs.append(slopes[j] - slopes[j - 1])

    # Relative to charge 2, charge 3 has two extra repelling pairs and
    # charge 4 has five. Assign an order-of-magnitude 40 A^2 per extra pair.
    w0[0, idx['charge_is_3']] = 80.
    w0[0, idx['charge_is_4']] = 200.

    # Approximate residue packing volumes (A^3); the CAM group on cysteine
    # adds about 55 A^3. Normalize to 1.22 A^3/Da for typical protein
    # composition. A volume perturbation changes area by about 0.1 A^-1
    # times its volume for a peptide of roughly 2000 Da.
    volumes = {'A': 88.6, 'C': 163.5, 'D': 111.1, 'E': 138.4,
               'F': 189.9, 'G': 60.1, 'H': 153.2, 'I': 166.7,
               'K': 168.6, 'L': 166.7, 'M': 162.9, 'N': 114.1,
               'P': 112.7, 'Q': 143.8, 'R': 173.4, 'S': 89.0,
               'T': 116.1, 'V': 140.0, 'W': 227.8, 'Y': 193.6}
    for aa, volume in volumes.items():
        w0[0, idx['n_' + aa]] += 0.1 * volume
    w0[0, idx['mass']] -= 0.1 * 1.22
    bias[0] += 0.1 * 1.22 * 18.010565

    # Smaller conformational effects beyond excluded volume.
    w0[0, idx['length']] += -2.0 * 0.05 + 0.5 * 0.07 + 0.8 * 0.12
    w0[0, idx['n_P']] += 2.0
    w0[0, idx['n_G']] += -0.5
    w0[0, idx['n_acidic']] += -0.8

    return {'W0': w0, 'b': bias, 'W1': np.array(rows),
            'b1': np.array(offsets), 'W2': np.array([outputs])}
