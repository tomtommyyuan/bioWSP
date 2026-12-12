"""Hand-set HCD fragment intensities; no observations or fitted parameters.

Each ion series has an affine cleavage score and nine soft penalties. Ion
type and charge one-hots gate the corresponding ReLU units. The evaluator's
final clipping converts negative scores to absent predicted peaks.
"""

import numpy as np


def build(features, classes):
    if len(features) != 60 or len(set(features)) != 60 or len(classes) != 1:
        raise ValueError("Expected 60 distinct descriptors and one output")
    idx = {name: i for i, name in enumerate(features)}
    rows, biases, outputs = [], [], []

    def unit(terms, intercept, output, series, charge, extra_gate=None):
        # 8192 also dominates unscaled fragment m/z: even a singly charged
        # 29-residue all-tryptophan fragment is below 5400 Da/e.
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in terms.items():
            row[idx[name]] += value
        gates = ["ion_is_" + series, "frag_charge_is_" + str(charge)]
        if extra_gate is not None:
            gates.append(extra_gate)
        for name in gates:
            row[idx[name]] += 8192.0
        rows.append(row)
        biases.append(intercept - 8192.0 * len(gates))
        outputs.append(output)

    # Modest local effects, except the well-established proline preference.
    # The stronger acidic-residue effect under proton sequestration is below.
    nside = dict(zip(
        "ACDEFGHIKLMNPQRSTVWY",
        (0.00, -0.04, 0.10, 0.04, 0.14, -0.08, 0.15, 0.12, -0.12,
         0.13, 0.09, -0.07, -0.65, -0.03, -0.20, -0.06, -0.03,
         0.08, 0.16, 0.15),
    ))
    cside = dict(zip(
        "ACDEFGHIKLMNPQRSTVWY",
        (0.00, -0.04, -0.08, -0.08, -0.03, 0.12, 0.10, -0.04, -0.10,
         -0.02, 0.00, 0.02, 1.15, 0.02, -0.08, 0.06, 0.03,
         -0.02, 0.02, 0.02),
    ))

    # All entries are physical heuristics chosen by hand. A threshold and
    # slope specify a one-sided linear penalty, not a fitted distribution.
    configs = [
        dict(series="y", charge=1, base=0.94, zref=2, zslope=-0.14,
             local=1.00, basic=(0.08, 0.04, 0.04),
             small=(3.0, 0.27), low_mz=(220.0, 0.0030),
             high_mz=(950.0, 0.00042), long=(10.0, 0.018),
             upper=(0.98, 0.30, 2.0), competition=0.80,
             lower=(0.12, 0.00, 0.90), capacity=(0.35, 0.20), end=0.22),
        dict(series="b", charge=1, base=0.35, zref=2, zslope=-0.04,
             local=0.34, basic=(0.20, 0.12, 0.10),
             small=(2.0, 1.50), low_mz=(180.0, 0.0020),
             high_mz=(950.0, 0.00012), long=(6.0, 0.021),
             upper=(1.00, 0.30, 0.85), competition=0.55,
             lower=(0.10, 0.00, 0.25), capacity=(0.35, 0.20), end=0.07),
        dict(series="y", charge=2, base=0.78, zref=3, zslope=0.22,
             local=0.68, basic=(0.07, 0.04, 0.045),
             small=(4.0, 0.30), low_mz=(250.0, 0.0040),
             high_mz=(1000.0, 0.00035), long=(20.0, 0.012),
             upper=(1.05, 0.28, 1.20), competition=1.60,
             lower=(0.52, 0.14, 0.85), capacity=(4.20, 0.32), end=0.18),
        dict(series="b", charge=2, base=0.24, zref=3, zslope=0.065,
             local=0.23, basic=(0.12, 0.08, 0.07),
             small=(4.0, 0.22), low_mz=(250.0, 0.0018),
             high_mz=(1000.0, 0.00008), long=(15.0, 0.009),
             upper=(1.05, 0.28, 0.50), competition=0.70,
             lower=(0.52, 0.14, 0.28), capacity=(3.50, 0.16), end=0.04),
        dict(series="y", charge=3, base=0.46, zref=4, zslope=0.20,
             local=0.38, basic=(0.05, 0.035, 0.03),
             small=(7.0, 0.24), low_mz=(300.0, 0.0030),
             high_mz=(1000.0, 0.00025), long=(25.0, 0.008),
             upper=(1.15, 0.25, 0.65), competition=1.30,
             lower=(0.76, 0.12, 1.00), capacity=(6.80, 0.28), end=0.12),
        dict(series="b", charge=3, base=0.11, zref=4, zslope=0.06,
             local=0.12, basic=(0.06, 0.05, 0.035),
             small=(7.0, 0.12), low_mz=(300.0, 0.0014),
             high_mz=(1000.0, 0.00006), long=(22.0, 0.006),
             upper=(1.15, 0.25, 0.25), competition=0.40,
             lower=(0.76, 0.12, 0.35), capacity=(6.10, 0.11), end=0.025),
    ]

    for cfg in configs:
        series, charge = cfg["series"], cfg["charge"]

        def add(terms, intercept, output):
            unit(terms, intercept, output, series, charge)

        terms = {"precursor_charge": cfg["zslope"]}
        for prefix, preferences in (("nside_", nside), ("cside_", cside)):
            for residue, preference in preferences.items():
                terms[prefix + residue] = cfg["local"] * preference
        for residue, value in zip("RKH", cfg["basic"]):
            terms["frag_n_" + residue] = value
        terms["cterm_is_R"] = 0.03 if series == "y" else -0.02
        terms["rest_n_R"] = -0.04 if series == "y" else -0.015
        add(terms, cfg["base"] - cfg["zslope"] * cfg["zref"], 1.0)

        # Very short ions, low m/z and long, energetic fragments are less
        # likely to survive and appear as intact annotated b/y peaks.
        threshold, slope = cfg["small"]
        add({"frag_length": -1.0}, threshold, -slope)
        threshold, slope = cfg["low_mz"]
        add({"frag_mz": -1.0}, threshold, -slope)
        threshold, slope = cfg["high_mz"]
        add({"frag_mz": 1.0}, -threshold, -slope)
        threshold, slope = cfg["long"]
        add({"frag_length": 1.0}, -threshold, -slope)

        # Charge moves toward larger fragments and their basic sites.
        # Raising precursor charge shifts intensity away from large 1+ ions.
        threshold, zshift, slope = cfg["upper"]
        charge_sites = {
            1: (0.18, 0.12, 0.08, -0.12, -0.07, -0.04),
            2: (0.15, 0.10, 0.07, -0.10, -0.06, -0.03),
            3: (0.12, 0.08, 0.05, -0.08, -0.05, -0.02),
        }[charge]
        terms = {"frag_rel_length": 1.0, "precursor_charge": zshift}
        for name, value in zip(
            ("frag_n_R", "frag_n_K", "frag_n_H",
             "rest_n_R", "rest_n_K", "rest_n_H"), charge_sites
        ):
            terms[name] = value
        add(terms, -threshold - zshift * cfg["zref"], -slope)

        # Retaining all precursor charges usually requires a large fragment
        # and a complement with few strong proton-binding sites.
        rest_sites = (0.65, 0.30, 0.10) if charge == 1 else (0.35, 0.20, 0.10)
        terms = {"precursor_charge": -1.0, "frag_rel_length": -0.95}
        for residue, value in zip("RKH", rest_sites):
            terms["rest_n_" + residue] = value
        add(terms, charge + (0.55 if charge == 1 else 1.05),
            -cfg["competition"])

        # Higher-charge fragments become plausible at smaller relative
        # lengths when the precursor has more charge or they contain basics.
        threshold, zshift, slope = cfg["lower"]
        terms = {"frag_rel_length": -1.0, "precursor_charge": -zshift}
        if charge > 1:
            terms.update(frag_n_R=-0.08, frag_n_K=-0.05, frag_n_H=-0.03,
                         rest_n_R=0.06, rest_n_K=0.04, rest_n_H=0.02)
        add(terms, threshold + zshift * cfg["zref"], -slope)

        # Coulomb repulsion disfavors packing several protons into a short
        # fragment, particularly one without basic side chains.
        threshold, slope = cfg["capacity"]
        if charge == 1:
            terms = dict(frag_length=-0.04, frag_n_R=-0.50,
                         frag_n_K=-0.35, frag_n_H=-0.20, rest_n_R=0.10)
        else:
            terms = dict(frag_length=-0.30, frag_n_R=-1.30,
                         frag_n_K=-1.00, frag_n_H=-0.80)
        add(terms, threshold, -slope)

        # A modest taper for loss of just one residue at the other terminus.
        add({"peptide_length": -1.0, "frag_length": 1.0}, 2.0, -cfg["end"])

    # Additional C-terminal-to-Asp cleavage when protons are sequestered.
    # Two hinges give a bounded bonus: strength * clip(site_score - z + .6, 0, 1).
    # It is restricted to singly charged products, favored in this regime.
    mobility = dict(frag_n_R=1.0, rest_n_R=1.0,
                    frag_n_K=0.60, rest_n_K=0.60,
                    frag_n_H=0.25, rest_n_H=0.25, precursor_charge=-1.0)
    for series, strength in (("y", 0.45), ("b", 0.16)):
        unit(mobility, 0.60, strength, series, 1, "nside_D")
        unit(mobility, -0.40, -strength, series, 1, "nside_D")

    assert len(rows) == 64
    return {
        "W0": np.zeros((1, len(features)), dtype=np.float64),
        "b": np.zeros(1, dtype=np.float64),
        "W1": np.stack(rows),
        "b1": np.asarray(biases, dtype=np.float64),
        "W2": np.asarray(outputs, dtype=np.float64)[None, :],
    }
