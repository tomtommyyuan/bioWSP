import numpy as np


def build(features, classes):
    """Hand-set interface energetics; positive output means weaker binding.

    All constants are physical priors. There is no fitting, data access, or
    state. A pair of ReLUs implements min(max(d, 0), s), where d is a
    side-chain energy loss and s >= 0 is the structural evidence for it.
    """
    amino_acids = "ACDEFGHIKLMNPQRSTVWY"
    expected = (
        ["wt_" + aa for aa in amino_acids]
        + ["mut_" + aa for aa in amino_acids]
        + [
            "d_hydropathy", "d_sidechain_heavy_atoms", "d_formal_charge",
            "sasa_unbound_A2", "sasa_bound_A2", "sasa_buried_A2",
            "min_dist_partner_A", "partner_atoms_5A", "partner_atoms_8A",
            "own_side_atoms_8A", "interface_area_A2", "temperature_K",
        ]
    )
    if len(features) != 52 or set(features) != set(expected):
        raise ValueError("Expected the 52 named amino-acid and structure features")
    if list(classes) != ["ddg_kcal_mol"]:
        raise ValueError("Expected the single ddg_kcal_mol target")
    idx = {name: i for i, name in enumerate(features)}
    rows, biases, outputs = [], [], []

    def vector(coefficients):
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in coefficients.items():
            row[idx[name]] = value
        return row

    def hidden(row, bias, output):
        rows.append(row.copy())
        biases.append(float(bias))
        outputs.append(float(output))

    def capped_positive(delta, support, weight, delta_bias=0.0,
                        support_bias=0.0):
        # relu(d) - relu(d-s) = min(max(d, 0), s), provided s >= 0.
        hidden(delta, delta_bias, weight)
        hidden(delta - support, delta_bias - support_bias, -weight)

    def identity_difference(values):
        # Positive means the mutant has lost a wild-type property.
        return vector({
            prefix + aa: sign * values.get(aa, 0.0)
            for prefix, sign in (("wt_", 1.0), ("mut_", -1.0))
            for aa in amino_acids
        })

    def contact_energy(values, burial_slope, contact_slope, gain_fraction):
        delta = identity_difference(values)
        support = vector({
            "sasa_buried_A2": burial_slope,
            "partner_atoms_5A": contact_slope,
        })
        capped_positive(delta, support, 1.0)
        # New contacts are less certain than removal of existing contacts:
        # the mutant structure and the partner's chemical identities are absent.
        capped_positive(-delta, support, -gain_fraction)

    # Maximum nonpolar contributions in kcal/mol. These represent effective
    # removable side-chain surface, not Kyte-Doolittle transfer energies.
    # Alanine retains a methyl group; it is not assigned zero surface energy.
    nonpolar = {
        "A": 0.12, "C": 0.55, "D": 0.06, "E": 0.10,
        "F": 1.40, "G": 0.00, "H": 0.45, "I": 1.12,
        "K": 0.38, "L": 1.12, "M": 1.00, "N": 0.08,
        "P": 0.42, "Q": 0.18, "R": 0.40, "S": 0.12,
        "T": 0.30, "V": 0.80, "W": 1.85, "Y": 1.35,
    }
    contact_energy(nonpolar, 0.010, 0.004, 0.35)

    # Aromatic packing adds shape-specific contacts beyond nonpolar burial.
    contact_energy({"F": 0.55, "H": 0.20, "W": 1.10, "Y": 0.70},
                   0.008, 0.006, 0.25)

    # Modest expected ionic energies average over unknown partner charges,
    # dielectric environment, protonation, and solvent screening.
    contact_energy({"H": 0.12, "K": 0.85, "R": 1.50},
                   0.008, 0.006, 0.18)
    contact_energy({"D": 0.55, "E": 0.60},
                   0.006, 0.003, 0.18)

    # Charged donors/acceptors are already represented by the ionic terms.
    contact_energy({
        "C": 0.05, "H": 0.45, "N": 0.60, "Q": 0.60,
        "S": 0.28, "T": 0.28, "W": 0.12, "Y": 0.32,
    }, 0.006, 0.004, 0.22)

    # Small packing correction. Both cavities and enlargement can be costly;
    # most of the cavity cost is already in the lost-contact terms above.
    atom_delta = vector({"d_sidechain_heavy_atoms": 1.0})
    packing = vector({"sasa_buried_A2": 0.040, "partner_atoms_5A": 0.050})
    capped_positive(-atom_delta, packing, 0.040)
    capped_positive(atom_delta, packing, 0.080)

    # Only a complete +/- charge reversal activates these two penalties.
    charge_delta = vector({"d_formal_charge": 1.0})
    charge_support = vector({
        "sasa_buried_A2": 0.010, "partner_atoms_5A": 0.010,
    })
    capped_positive(charge_delta, charge_support, 0.40, delta_bias=-1.0)
    capped_positive(-charge_delta, charge_support, 0.40, delta_bias=-1.0)

    # Proline changes backbone geometry; glycine changes conformational
    # freedom. Own-side packing permits a small effect even away from the
    # interface, where most folding contributions cancel in binding ddG.
    backbone_support = vector({
        "sasa_buried_A2": 0.007,
        "partner_atoms_5A": 0.010,
        "own_side_atoms_8A": 0.002,
    })
    for aa, introduction_cost, removal_cost in (
        ("P", 0.65, 0.25), ("G", 0.22, 0.08),
    ):
        lost = identity_difference({aa: 1.0})
        capped_positive(-lost, backbone_support, introduction_cost)
        capped_positive(lost, backbone_support, removal_cost)

    # Extra sensitivity at deeply buried interface sites. Requiring burial
    # relative to unbound exposure avoids treating every large residue as a
    # hotspot. Subtracting the baseline hinge gives exactly zero for no change.
    hotspot = identity_difference({
        "C": 0.06, "F": 0.32, "H": 0.16, "I": 0.12,
        "K": 0.10, "L": 0.12, "M": 0.10, "N": 0.06,
        "Q": 0.06, "R": 0.42, "T": 0.03, "V": 0.07,
        "W": 0.65, "Y": 0.48,
    })
    central_burial = vector({
        "sasa_buried_A2": 0.020, "sasa_unbound_A2": -0.012,
    })
    hidden(central_burial + hotspot, -0.65, 1.0)
    hidden(central_burial, -0.65, -1.0)

    return {
        "W0": np.zeros((1, len(features)), dtype=np.float64),
        "b": np.zeros(1, dtype=np.float64),
        "W1": np.asarray(rows, dtype=np.float64),
        "b1": np.asarray(biases, dtype=np.float64),
        "W2": np.asarray([outputs], dtype=np.float64),
    }
