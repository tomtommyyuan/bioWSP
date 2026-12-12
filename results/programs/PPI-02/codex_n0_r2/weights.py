"""Hand-set interface energetics; no training, data access, or fitted constants."""

import numpy as np


def build(features, classes):
    """Return a single-hidden-layer model in kcal/mol (positive = weaker)."""
    if len(features) != 52 or len(set(features)) != 52 or len(classes) != 1:
        raise ValueError("Expected the 52 named features and one regression target")
    idx = {name: i for i, name in enumerate(features)}
    rows, biases, outputs = [], [], []

    def combine(*terms):
        result = {}
        for term in terms:
            for name, value in term.items():
                result[name] = result.get(name, 0.0) + value
        return result

    def scale(term, factor):
        return {name: factor * value for name, value in term.items()}

    def indicator(prefix, residues):
        return {prefix + aa: 1.0 for aa in residues}

    def change_group(old_group, new_group=None):
        if new_group is None:
            new_group = old_group
        return combine(indicator("wt_", old_group),
                       scale(indicator("mut_", new_group), -1.0))

    def unit(signal, bias, coefficient):
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in signal.items():
            row[idx[name]] = value
        rows.append(row)
        biases.append(float(bias))
        outputs.append(float(coefficient))

    def masked(signal, bias, condition, coefficient, true_value=1.0):
        # All these conditions are discrete: true_value when active, at least
        # one less otherwise. The 32-unit margin exceeds physical site scores.
        unit(combine(signal, scale(condition, 32.0)),
             bias - 32.0 * true_value, coefficient)

    def gated_site(predicate, threshold, coefficient, margin):
        # For our discrete predicates, the two hinges differ by exactly site
        # above threshold and by zero below it. Site is nonnegative. Thresholds
        # lie halfway between possible values, with an >=8-unit safety gap.
        gate = scale(predicate, margin)
        unit(combine(site, gate), -margin * threshold, coefficient)
        unit(gate, -margin * threshold, -coefficient)

    # About one unit of contact opportunity at 100 A^2 buried and 20 contacts.
    # No opportunity when neither burial nor direct partner contacts exist.
    site = {"sasa_buried_A2": 0.008, "partner_atoms_5A": 0.010}

    # Coarse side-chain contact capacities, in kcal/mol per site unit. These
    # deliberately use a quarter-unit grid, enabling exact gain attenuation
    # with a few hinges. Aromatics and arginine get the largest capacities.
    capacities = {
        "A": 0.25, "C": 0.50, "D": 0.50, "E": 0.50, "F": 1.50,
        "G": 0.00, "H": 0.75, "I": 1.00, "K": 0.75, "L": 1.00,
        "M": 1.00, "N": 0.50, "P": 0.50, "Q": 0.50, "R": 1.25,
        "S": 0.25, "T": 0.50, "V": 1.00, "W": 2.25, "Y": 1.75,
    }
    for capacity in sorted(set(capacities.values()) - {0.0}):
        group = "".join(aa for aa, value in capacities.items()
                        if value == capacity)
        masked(site, 0.0, indicator("wt_", group), capacity)
        masked(site, 0.0, indicator("mut_", group), -capacity)

    # The WT geometry supports estimates of lost contacts better than newly
    # formed ones. Credit only 20% of an increase in nominal contact capacity.
    # On the quarter-unit capacity grid the nine gates sum exactly to
    # 0.8 * site * max(capacity_mut - capacity_wt, 0), for physical site < 8.
    capacity_gain = combine(
        {"mut_" + aa: value for aa, value in capacities.items()},
        {"wt_" + aa: -value for aa, value in capacities.items()},
    )
    for step in range(9):
        gated_site(capacity_gain, 0.125 + 0.25 * step, 0.20, 64.0)

    # Added atoms also require space. Use small, increasing penalties for
    # expansions by >=1, >=3 and >=5 heavy atoms; no penalty for remote sites.
    expansion = {"d_sidechain_heavy_atoms": 1.0}
    for threshold, coefficient in ((0.5, 0.08), (2.5, 0.14), (4.5, 0.18)):
        gated_site(expansion, threshold, coefficient, 16.0)

    positive, negative = "KR", "DE"
    charge_contact = {"sasa_buried_A2": 0.006, "partner_atoms_5A": 0.008}
    masked(charge_contact, -0.25, change_group(positive), 0.55)
    masked(charge_contact, -0.25, change_group(negative), 0.40)

    # A new, substantially buried charge may pay a desolvation cost. Charge
    # sign alone cannot establish whether a complementary partner is present.
    charge_burial = {"sasa_buried_A2": 0.006, "sasa_bound_A2": -0.004}
    masked(charge_burial, -0.35, scale(change_group(positive), -1.0), 0.45)
    masked(charge_burial, -0.35, scale(change_group(negative), -1.0), 0.45)

    reversal_site = {"sasa_buried_A2": 0.007, "partner_atoms_5A": 0.008}
    for old, new in ((positive, negative), (negative, positive)):
        reversal = combine(indicator("wt_", old), indicator("mut_", new))
        masked(reversal_site, -0.20, reversal, 0.60, true_value=2.0)

    # Loss of polar functionality matters mostly after appreciable engagement.
    polar_loss = change_group("DEHNQST", "DEHKNQRSTWY")
    masked(site, -0.20, polar_loss, 0.35)

    # Removing an exposed polar side chain can release conformational/solvation
    # costs. Keep that credit small and require actual 5-A partner contacts.
    entropy_release = change_group("DEHKNQRST", "DEHKNQRSTWY")
    contact_switch = {"partner_atoms_5A": 1.0 / 6.0}
    masked(contact_switch, 0.0, entropy_release, -0.08)
    masked(contact_switch, -1.0, entropy_release, 0.08)

    # Fully occluded aromatic/arginine contacts can be hot spots. Remaining
    # bound-state solvent exposure suppresses this extra contribution.
    dry_core = {
        "sasa_buried_A2": 0.009,
        "sasa_bound_A2": -0.009,
        "partner_atoms_5A": 0.006,
    }
    masked(dry_core, -0.30, change_group("FWY"), 0.35)
    masked(dry_core, -0.30, change_group("R", "KR"), 0.25)

    # Glycine/proline alter backbone preferences as well as side-chain size.
    # Packing raises the concern, while distance suppresses remote effects.
    backbone = {
        "sasa_buried_A2": 0.004,
        "partner_atoms_5A": 0.006,
        "own_side_atoms_8A": 0.003,
        "min_dist_partner_A": -0.060,
    }
    masked(backbone, -0.20, scale(change_group("P"), -1.0), 1.25)
    masked(backbone, -0.20, change_group("P"), 0.45)
    masked(backbone, -0.20, scale(change_group("G"), -1.0), 0.30)
    masked(backbone, -0.20, change_group("G"), 0.45)

    # Insertion of a rigid ring is additionally risky in a tightly packed site.
    ring_space = {
        "sasa_buried_A2": 0.006,
        "sasa_bound_A2": -0.003,
        "own_side_atoms_8A": 0.003,
        "min_dist_partner_A": -0.055,
    }
    masked(ring_space, -0.20, scale(change_group("FWY"), -1.0), 0.60)

    if len(rows) > 64:
        raise AssertionError("Hidden layer exceeds the task's size limit")
    return {
        "W0": np.zeros((1, len(features)), dtype=np.float64),
        "b": np.zeros(1, dtype=np.float64),
        "W1": np.stack(rows),
        "b1": np.asarray(biases, dtype=np.float64),
        "W2": np.asarray(outputs, dtype=np.float64)[None, :],
    }
