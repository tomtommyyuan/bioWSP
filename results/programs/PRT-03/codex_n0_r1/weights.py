"""Hand-written HCD fragment-intensity rules, expressed as one ReLU layer.

There is deliberately no training, data access, or parameter estimation here.
All coefficients are mechanistic priors, in arbitrary within-spectrum units.
"""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    if len(features) != 60 or len(classes) != 1:
        raise ValueError("Expected 60 descriptors and one intensity output")

    rows, biases, outputs = [], [], []
    mask = 256.0
    single = ("frag_charge_is_1",)
    multiple = ("frag_charge_is_2", "frag_charge_is_3")
    valid = ("ion_is_y", "ion_is_b")
    charge = {
        "frag_charge_is_1": 1.0,
        "frag_charge_is_2": 2.0,
        "frag_charge_is_3": 3.0,
    }

    def combine(*parts):
        result = {}
        for scale, terms in parts:
            for name, value in terms.items():
                result[name] = result.get(name, 0.0) + scale * value
        return result

    def unit(terms, bias, output, gates=()):
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in terms.items():
            row[idx[name]] += value
        # Each gate is a set of mutually exclusive indicator features. Its sum
        # must equal one. 256 exceeds the ungated expressions on valid inputs.
        for gate in gates:
            for name in gate:
                row[idx[name]] += mask
            bias -= mask
        rows.append(row)
        biases.append(bias)
        outputs.append(output)

    # A rough charge-partition coordinate. Basic sites retain protons; the
    # terminal basic residue and the longer backbone favor charge on y ions.
    # Absolute and fractional length together accommodate different lengths.
    expected_charge = {
        "precursor_charge": 0.45,
        "frag_rel_length": 0.65,
        "frag_length": 0.025,
        "ion_is_y": 0.15,
        "frag_n_R": 0.14,
        "frag_n_K": 0.08,
        "frag_n_H": 0.04,
        "rest_n_R": -0.12,
        "rest_n_K": -0.07,
        "rest_n_H": -0.02,
    }
    expected_bias = -0.65

    def charge_profile(series, height, height_bias, scale, extra_gates=()):
        gates = ((series,),) + tuple(extra_gates)
        # Charge one has a plateau: an expected charge below one must not
        # eliminate the only appreciable charged product of a short fragment.
        # relu(h + 1 - e) - relu(1 - e) = clip(h + 1 - e, 0, h).
        unit(combine((1, height), (-1, expected_charge)),
             height_bias + 1.0 - expected_bias, scale, gates + (single,))
        unit(combine((-1, expected_charge)),
             1.0 - expected_bias, -scale, gates + (single,))

        # For higher charges, a triangular window centered on the partition
        # coordinate: relu(d+h) - 2 relu(d) + relu(d-h), d = q-e.
        difference = combine((1, charge), (-1, expected_charge))
        unit(combine((1, difference), (1, height)),
             -expected_bias + height_bias, scale, gates + (multiple,))
        unit(difference, -expected_bias, -2.0 * scale, gates + (multiple,))
        unit(combine((1, difference), (-1, height)),
             -expected_bias - height_bias, scale, gates + (multiple,))

    # Small local cleavage preferences. The larger proline and restricted-
    # mobility acidic effects are separate rules, below.
    nside = {
        "A": 0.000, "C": -0.010, "D": 0.080, "E": 0.035,
        "F": 0.055, "G": -0.015, "H": 0.040, "I": 0.045,
        "K": -0.040, "L": 0.070, "M": 0.030, "N": -0.015,
        "P": -0.320, "Q": -0.015, "R": -0.080, "S": -0.035,
        "T": -0.025, "V": 0.040, "W": 0.055, "Y": 0.055,
    }
    cside = {
        "A": 0.015, "C": -0.015, "D": -0.065, "E": -0.040,
        "F": 0.000, "G": 0.085, "H": -0.025, "I": -0.035,
        "K": -0.045, "L": -0.005, "M": 0.000, "N": 0.000,
        "P": 0.000, "Q": 0.000, "R": -0.090, "S": 0.040,
        "T": 0.020, "V": -0.045, "W": 0.000, "Y": 0.000,
    }
    chemistry = {"nside_" + aa: value for aa, value in nside.items()}
    chemistry.update({"cside_" + aa: value for aa, value in cside.items()})
    chemistry.update({"frag_n_acidic": -0.007, "frag_charge_is_3": -0.100})
    y_height = combine((1, chemistry), (1, {"cterm_is_R": 0.035}))
    b_height = combine((1, chemistry), (1, {
        "frag_n_R": 0.080, "frag_n_K": 0.040, "frag_n_H": 0.020,
        "cterm_is_R": -0.040, "nside_P": 0.040,
    }))
    charge_profile("ion_is_y", y_height, 0.920, 0.850)
    charge_profile("ion_is_b", b_height, 0.920, 0.280)

    # Cleavage N-terminal to proline is strongly favored by mobile protons.
    # Give its extra signal the same charge-distribution structure as the
    # baseline, so this motif does not indiscriminately light up all charges.
    charge_profile("ion_is_y", {"nside_P": -0.350, "nside_D": -0.100},
                   0.900, 1.150, (("cside_P",),))
    charge_profile("ion_is_b", {"nside_P": -0.300, "nside_D": -0.050},
                   0.850, 0.220, (("cside_P",),))

    # Arg binds protons most strongly, then Lys and His. An acidic side chain
    # can promote cleavage after D (and, more weakly, E) when backbone proton
    # mobility is limited. Cap these corrections for unusually basic peptides.
    bound = {
        "frag_n_R": 1.0, "rest_n_R": 1.0,
        "frag_n_K": 0.5, "rest_n_K": 0.5,
        "frag_n_H": 0.25, "rest_n_H": 0.25,
        "precursor_charge": -1.0,
    }
    for residue, slope, offset, cap in (
        ("D", 0.50, 0.50, 0.90),
        ("E", 0.25, 0.20, 0.40),
    ):
        for series, scale in (("ion_is_y", 0.90), ("ion_is_b", 0.35)):
            gates = ((series,), single, ("nside_" + residue,))
            terms = combine((slope, bound))
            unit(terms, offset, scale, gates)
            unit(terms, offset - cap, -scale, gates)

    # Attenuate the proline effect if essentially every proton is sequestered.
    immobile = {
        "frag_n_R": 1.0, "rest_n_R": 1.0,
        "frag_n_K": 0.30, "rest_n_K": 0.30,
        "frag_n_H": 0.15, "rest_n_H": 0.15,
        "precursor_charge": -1.0,
    }
    for series, charge_gate, scale in (
        ("ion_is_y", single, 0.60),
        ("ion_is_y", multiple, 0.45),
        ("ion_is_b", single + multiple, 0.10),
    ):
        gates = ((series,), charge_gate, ("cside_P",))
        unit(immobile, 1.0, -scale, gates)
        unit(immobile, 0.0, scale, gates)

    # Small y ions have fewer productive pathways. y1-R remains appreciable.
    unit({"frag_length": -1.0}, 3.0, -0.170, (("ion_is_y",), single))
    unit({"frag_length": -1.0}, 2.0, 0.100,
         (("ion_is_y",), single, ("cterm_is_R",)))
    unit({"precursor_charge": 1.0, "frag_length": -1.0}, -2.0, 0.100,
         (("ion_is_y",), single))

    # b1 lacks the usual stable b-ion ring; b2 often is a stable product.
    unit({"frag_length": -1.0}, 2.0, -0.850, (("ion_is_b",),))
    for knot, scale in ((1.0, 0.100), (2.0, -0.200), (3.0, 0.100)):
        unit({"frag_length": 1.0}, -knot, scale, (("ion_is_b",), single))
    unit({"frag_length": 1.0}, -5.0, -0.014, (("ion_is_b",), single))

    # A small terminal-bond penalty and a gentle high-mass survival envelope.
    for series, scale in (("ion_is_y", -0.070), ("ion_is_b", -0.060)):
        unit({"frag_length": 1.0, "peptide_length": -1.0}, 2.0, scale,
             ((series,),))
    unit({"frag_mz": -1.0}, 115.0, -0.007, (valid,))
    unit({"frag_mz": 1.0}, -1050.0, -0.00012, (valid,))

    # Coulomb repulsion makes very small multiply charged fragments unlikely.
    unit(combine((3.3, charge), (1, {"frag_length": -1.0})),
         -2.0, -0.220, (valid, multiple))

    # Retaining every precursor charge is uncommon if a charged complement
    # can form. The second hinge cancels the penalty for a 1+ precursor.
    unit(combine((1, charge), (1, {"precursor_charge": -1.0})),
         1.0, -0.700, (valid,))
    unit(combine((1, charge), (1, {"precursor_charge": -2.0})),
         2.0, 0.700, (valid,))
    # The very largest y fragments can occasionally retain all the charges.
    unit(combine((mask, charge), (1, {
        "precursor_charge": -mask, "frag_rel_length": 5.0,
    })), -4.0, 0.250, (("ion_is_y",), multiple))

    # Penalize excess charge relative to backbone size and local basic sites.
    unit(combine((1, charge), (1, {
        "frag_length": -0.120,
        "frag_n_R": -0.750, "frag_n_K": -0.600, "frag_n_H": -0.350,
        "ion_is_b": -0.650, "ion_is_y": -0.250,
    })), -0.350, -0.300, (valid,))
    # A complement with enough strong bases can take the available protons.
    unit(combine((0.85, charge), (1, {
        "rest_n_R": 1.050, "rest_n_K": 0.600, "rest_n_H": 0.300,
        "precursor_charge": -1.0, "frag_length": -0.035,
        "frag_n_R": -0.600, "frag_n_K": -0.350, "frag_n_H": -0.150,
    })), 0.0, -0.250, (valid,))

    if not 1 <= len(rows) <= 64:
        raise ValueError("Hidden-layer size is outside the task's limits")
    return {
        "W0": np.zeros((1, len(features)), dtype=np.float64),
        "b": np.zeros(1, dtype=np.float64),
        "W1": np.stack(rows),
        "b1": np.asarray(biases, dtype=np.float64),
        "W2": np.asarray(outputs, dtype=np.float64)[None, :],
    }
