"""Hand-set HCD fragmentation priors; no data, fitting, or randomness."""

import numpy as np


def build(features, classes):
    """Return a single shared, shallow ReLU model in the requested format."""
    if len(classes) != 1:
        raise ValueError("This model has one intensity output.")
    idx = {name: i for i, name in enumerate(features)}
    width = len(features)
    w0 = np.zeros((1, width), dtype=np.float64)
    rows, offsets, outputs = [], [], []

    def linear(name, value):
        w0[0, idx[name]] += value

    def hinge(terms, offset, weight, gates=()):
        # On physical inputs, 64 exceeds every gated affine expression.
        # Thus a missing binary gate turns the entire hidden unit off.
        row = np.zeros(width, dtype=np.float64)
        for name, value in terms.items():
            row[idx[name]] += value
        for name in gates:
            row[idx[name]] += 64.0
            offset -= 64.0
        rows.append(row)
        offsets.append(float(offset))
        outputs.append(float(weight))

    # Broad intensity envelopes. The same equations apply at every bond;
    # channel selection uses only the supplied ion/charge indicators.
    for series in ("y", "b"):
        is_y = series == "y"
        gates = ("ion_is_" + series, "frag_charge_is_1")
        # Singly charged y ions dominate ordinary doubly protonated tryptic
        # spectra. Short b ions are weaker, and long b ions decay sooner.
        hinge({"precursor_charge": -0.020 if is_y else -0.012},
              0.640 if is_y else 0.324, 1.0, gates)
        hinge({"frag_length": -1.0}, 5.0 if is_y else 4.0,
              -0.075 if is_y else -0.043, gates)
        hinge({"frag_length": 1.0, "precursor_charge": 1.5},
              -11.0 if is_y else -9.0,
              -0.020 if is_y else -0.016, gates)
        hinge({"frag_rel_length": 1.0,
               "precursor_charge": 0.23 if is_y else 0.22},
              -1.30 if is_y else -1.16,
              -0.48 if is_y else -0.30, gates)

        gates = ("ion_is_" + series, "frag_charge_is_2")
        hinge({}, 0.520 if is_y else 0.255, 1.0, gates)
        hinge({"frag_length": -1.0,
               "precursor_charge": -1.7 if is_y else -1.5},
              17.1 if is_y else 15.5,
              -0.055 if is_y else -0.037, gates)
        hinge({"frag_rel_length": -1.0, "precursor_charge": -0.15},
              0.93 if is_y else 1.00,
              -0.45 if is_y else -0.32, gates)
        hinge({"frag_rel_length": 1.0, "precursor_charge": 0.18},
              -1.49 if is_y else -1.51,
              -0.50 if is_y else -0.30, gates)
        hinge({"precursor_charge": -1.0}, 3.0,
              -0.30 if is_y else -0.20, gates)

        gates = ("ion_is_" + series, "frag_charge_is_3")
        hinge({}, 0.340 if is_y else 0.180, 1.0, gates)
        hinge({"frag_length": -1.0, "precursor_charge": -1.5},
              22.0, -0.035 if is_y else -0.027, gates)
        hinge({"frag_rel_length": -1.0, "precursor_charge": -0.13},
              1.17, -0.45 if is_y else -0.32, gates)
        hinge({"frag_rel_length": 1.0, "precursor_charge": 0.16},
              -1.61, -0.40 if is_y else -0.28, gates)
        hinge({"precursor_charge": -1.0}, 4.0,
              -0.22 if is_y else -0.16, gates)

    # Modest local cleavage preferences, in addition to the major proline
    # and proton-mobility effects below. S/T/N/Q can divert signal to losses.
    nside = {
        "A": 0.010, "C": -0.030, "D": 0.035, "E": 0.015,
        "F": 0.070, "G": -0.025, "H": 0.015, "I": 0.040,
        "K": -0.045, "L": 0.045, "M": 0.030, "N": -0.025,
        "P": -0.330, "Q": -0.015, "R": -0.090, "S": -0.030,
        "T": -0.020, "V": 0.020, "W": 0.055, "Y": 0.065,
    }
    cside = {
        "A": 0.005, "C": -0.030, "D": -0.020, "E": -0.020,
        "F": 0.010, "G": 0.040, "H": 0.025, "I": -0.025,
        "K": -0.065, "L": -0.010, "M": 0.000, "N": 0.000,
        "P": 0.000, "Q": 0.005, "R": -0.080, "S": 0.025,
        "T": 0.010, "V": -0.030, "W": 0.005, "Y": 0.005,
    }
    for aa, value in nside.items():
        linear("nside_" + aa, value)
    for aa, value in cside.items():
        linear("cside_" + aa, value)

    # Cleavage N-terminal to proline especially favors the charged y side.
    # Charge-specific strengths keep this effect small for rare 3+ products.
    for series, strengths in (("y", (0.60, 0.38, 0.23)),
                              ("b", (0.15, 0.09, 0.05))):
        for charge, strength in enumerate(strengths, 1):
            hinge({"cside_P": 1.0}, 0.0, strength,
                  ("ion_is_" + series, "frag_charge_is_" + str(charge)))
    hinge({"nside_P": 1.0, "cside_P": 1.0}, -1.0, -0.26)

    # Arginine sequesters protons most strongly. A paired hinge gives a
    # bounded, residue-conditional bonus for acid-directed cleavage as the
    # number of strongly basic sites approaches the precursor charge.
    sequestration = {
        "frag_n_R": 1.0, "rest_n_R": 1.0,
        "frag_n_K": 0.40, "rest_n_K": 0.40,
        "frag_n_H": 0.20, "rest_n_H": 0.20,
        "precursor_charge": -1.0,
    }
    for residue, strength in (("D", 0.23), ("E", 0.10)):
        terms = dict(sequestration)
        terms["nside_" + residue] = 1.0
        hinge(terms, 0.5, strength)
        hinge(sequestration, 0.5, -strength)
    terms = dict(sequestration)
    terms["cside_P"] = 1.0
    hinge(terms, 0.0, -0.22)
    hinge(sequestration, 0.0, 0.22)

    # Proton retention and competition across the cleavage. These terms
    # also let missed-cleavage peptides depart from a length-only prior.
    for name, value in {
        "frag_n_R": 0.045, "frag_n_K": 0.025, "frag_n_H": 0.035,
        "rest_n_R": -0.025, "rest_n_K": -0.010, "rest_n_H": -0.008,
        "frag_n_acidic": -0.008,
    }.items():
        linear(name, value)

    charge_terms = {"frag_charge_is_1": 1.0,
                    "frag_charge_is_2": 2.0,
                    "frag_charge_is_3": 3.0}
    terms = {name: -value for name, value in charge_terms.items()}
    terms.update({"frag_n_R": 1.0, "frag_n_K": 0.65, "frag_n_H": 0.35})
    hinge(terms, -0.10, -0.18)

    terms = dict(charge_terms)
    terms.update({"frag_length": -0.10, "frag_n_R": -0.60,
                  "frag_n_K": -0.35, "frag_n_H": -0.25, "ion_is_b": -0.18})
    hinge(terms, -0.65, -0.27)

    terms = dict(charge_terms)
    terms.update({"rest_n_R": 0.95, "rest_n_K": 0.55,
                  "rest_n_H": 0.30, "precursor_charge": -1.0})
    hinge(terms, -0.20, -0.30)
    terms = dict(charge_terms)
    terms["precursor_charge"] = -1.0
    hinge(terms, 0.90, -0.42)

    basic_sites = {"frag_n_R": 1.0, "frag_n_K": 0.60, "frag_n_H": 0.40}
    hinge(basic_sites, -1.0, 0.12, ("frag_charge_is_2",))
    hinge(basic_sites, -1.7, 0.12, ("frag_charge_is_3",))

    # A b1 ion lacks the ordinary b-ion oxazolone structure. Low-mass and
    # very high-mass ions get conservative detection/survival penalties.
    hinge({"frag_length": -1.0}, 2.0, -1.50, ("ion_is_b",))
    hinge({"frag_mz": -1.0}, 160.0, -0.0030)
    hinge({"frag_mz": 1.0}, -1050.0, -0.00013)
    hinge({"frag_length": 1.0, "peptide_length": -1.0}, 2.0, -0.035)

    # Stable terminal arginine y1; histidine-assisted cleavage on the b side.
    hinge({"frag_length": -1.0}, 2.0, 0.08,
          ("ion_is_y", "frag_charge_is_1", "cterm_is_R"))
    hinge({"nside_H": 1.0}, 0.0, 0.06,
          ("ion_is_b", "frag_charge_is_1"))

    assert 1 <= len(rows) <= 64
    return {
        "W0": w0,
        "b": np.zeros(1, dtype=np.float64),
        "W1": np.stack(rows),
        "b1": np.asarray(offsets, dtype=np.float64),
        "W2": np.asarray([outputs], dtype=np.float64),
    }
