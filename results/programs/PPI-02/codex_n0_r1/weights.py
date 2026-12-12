import numpy as np


def build(features, classes):
    """Hand-set interface energetics, with positive ddG meaning weaker binding.

    All constants are physical priors; there is no data access or estimation.
    The hidden units implement capped, residue-gated contact-loss estimates.
    """
    idx = {name: i for i, name in enumerate(features)}
    if len(features) != 52 or len(idx) != 52 or len(classes) != 1:
        raise ValueError("Expected 52 distinct features and one regression target")
    aa = "ACDEFGHIKLMNPQRSTVWY"
    atoms = dict(zip(aa, (1, 2, 4, 5, 7, 0, 6, 4, 5, 4,
                          4, 4, 3, 5, 7, 2, 3, 3, 10, 8)))
    # Approximate upper, typical local losses for a fully engaged Ala scan.
    # These are deliberately smaller than gas-phase interaction energies.
    loss = dict(zip(aa, (0.35, 0.95, 1.10, 1.00, 2.50, 0.00, 1.55,
                         1.65, 1.35, 1.65, 1.55, 1.00, 0.55, 1.05,
                         2.40, 0.55, 0.75, 1.25, 3.60, 2.90)))
    aliphatic = set("VILM")
    aromatic = set("FWY")
    polar = set("STNQ")
    acidic = set("DE")
    basic = set("KR")
    charged = acidic | basic

    def retained(wt, mut):
        """Fraction of an Ala-scan interaction plausibly kept by a replacement."""
        if wt == mut:
            return 1.0
        if mut in "AG":
            return 0.0
        if wt == "A":
            return 1.0  # Enlargement is handled separately.
        ratio = min(1.0, max(0.0, (atoms[mut] - 1) / (atoms[wt] - 1)))
        similarity = 0.10
        if wt in aliphatic:
            if mut in aliphatic:
                similarity = 0.95 if {wt, mut} == {"I", "L"} else 0.90
            elif mut in aromatic:
                similarity = 0.75
            elif mut == "C":
                similarity = 0.65
            elif mut in polar:
                similarity = 0.25
            elif mut in charged:
                similarity = 0.20
        elif wt in aromatic:
            if mut in aromatic:
                similarity = 0.92 if {wt, mut} == {"F", "Y"} else 0.88
            elif mut == "H":
                similarity = 0.65
            elif mut in aliphatic:
                similarity = 0.60
            elif mut == "C":
                similarity = 0.35
        elif wt in acidic:
            if mut in acidic:
                similarity = 0.90
            elif mut in "NQ":
                similarity = 0.60
            elif mut in basic:
                similarity = 0.0
            elif mut in "STH":
                similarity = 0.30
            else:
                similarity = 0.05
        elif wt in basic:
            if mut in basic:
                similarity = 0.85
            elif mut in acidic:
                similarity = 0.0
            elif mut in "HNQST":
                similarity = 0.30
            else:
                similarity = 0.20
        elif wt in polar:
            if mut in polar:
                similarity = 0.90 if {wt, mut} in ({"S", "T"}, {"N", "Q"}) else 0.65
            elif mut in acidic and wt in "NQ":
                similarity = 0.60
            elif mut in charged or mut == "H":
                similarity = 0.45
            elif mut == "C":
                similarity = 0.60
            else:
                similarity = 0.20
        elif wt == "H":
            if mut in aromatic:
                similarity = 0.65
            elif mut in polar:
                similarity = 0.40
            elif mut in charged:
                similarity = 0.35
        elif wt == "C":
            if mut in "ST":
                similarity = 0.60
            elif mut in aliphatic:
                similarity = 0.65
            elif mut in aromatic:
                similarity = 0.45
        elif wt == "P":
            similarity = 0.15
        return similarity * ratio

    rows, biases, outputs = [], [], []

    def row(values):
        result = np.zeros(len(features), dtype=np.float64)
        for name, value in values.items():
            result[idx[name]] = value
        return result

    def gate_loss(score, intercept, severity, gates, coefficient):
        """Add two ReLUs: c * [relu(s + q - 1) - relu(s - 1)].

        q is in [0,1] on one-hot inputs. For q=1 this is c*clip(s,0,1);
        q=0 gives exactly zero. Retained chemistry delays loss until greater
        burial. Every group in gates must match. The 16-unit gate margin is
        well above the score of a physically possible residue environment.
        """
        base = row(score)
        bias = intercept - 1.0
        for prefix, members in gates:
            for residue in members:
                base[idx[prefix + residue]] += 16.0
            bias -= 16.0
        rows.extend((base + row(severity), base.copy()))
        biases.extend((bias, bias))
        outputs.extend((coefficient, -coefficient))

    # Surface burial is the primary evidence. Close contacts add support;
    # residual exposure modestly reduces the estimate at a wet interface rim.
    contact = {"sasa_buried_A2": 1.0 / 125.0,
               "partner_atoms_5A": 1.0 / 100.0,
               "sasa_bound_A2": -1.0 / 1200.0}
    all_mut = {"mut_" + a: 1.0 for a in aa}

    # 38 units: individual side-chain losses, including A -> G.
    for wt in aa:
        if wt == "G":
            continue
        severity = {"mut_" + mut: 1.0 - retained(wt, mut) for mut in aa}
        gate_loss(contact, -0.02, severity, [("wt_", wt)], loss[wt])

    # Four units: small possible gains from adding nonpolar contact area.
    # Their scale is much smaller than deletion losses because a wild-type
    # structure cannot tell us whether an added side chain actually fits.
    aromatic_gain = {a: 1.0 for a in aa}
    aromatic_gain.update({a: 0.0 for a in aromatic})
    aromatic_gain.update({a: 0.25 for a in aliphatic})
    aromatic_gain.update(H=0.50, P=0.55, C=0.45, K=0.85, R=0.85)
    aliphatic_gain = {a: 1.0 for a in aa}
    aliphatic_gain.update({a: 0.0 for a in aliphatic | aromatic})
    aliphatic_gain.update(A=0.65, T=0.65, C=0.50, H=0.35,
                          P=0.35, K=0.80, R=0.80)
    for members, potential, scale in (
            (aromatic, aromatic_gain, -0.45),
            (aliphatic, aliphatic_gain, -0.25)):
        gate_loss(contact, -0.02, {"wt_" + a: potential[a] for a in aa},
                  [("mut_", members)], scale)

    # Eight units: modest backbone/entropy priors, applied near the interface.
    for mut, scale in (("G", 0.40), ("P", 1.00)):
        gate_loss(contact, -0.02,
                  {"wt_" + a: float(a != mut) for a in aa},
                  [("mut_", mut)], scale)
    gate_loss(contact, -0.02,
              {"mut_" + a: float(a != "P") for a in aa}, [("wt_", "P")], 0.35)
    gate_loss(contact, -0.02,
              {"mut_" + a: min(1.0, atoms[a] / 4.0) for a in aa},
              [("wt_", "G")], 0.55)

    # Six units: reversal of a pre-existing charge is worse than deletion;
    # adding a charge carries only a small penalty when substantially buried.
    for old, new in ((acidic, basic), (basic, acidic)):
        gate_loss(contact, -0.02, all_mut,
                  [("wt_", old), ("mut_", new)], 0.65)
    gate_loss(contact, -0.35, all_mut,
              [("wt_", set(aa) - charged), ("mut_", charged)], 0.55)

    # Four units: side-chain enlargement in an already crowded local site.
    # Distance suppresses this term away from the partner. Own-side packing
    # is not treated as binding energy on its own.
    crowding = {"sasa_buried_A2": 1.0 / 140.0,
                "partner_atoms_5A": 1.0 / 100.0,
                "own_side_atoms_8A": 0.003,
                "min_dist_partner_A": -0.04}
    gate_loss(crowding, -0.36, all_mut,
              [("wt_", "AGSCT"),
               ("mut_", "FWYRKILMQEH")], 0.45)
    gate_loss(crowding, -0.36, all_mut,
              [("wt_", "VILMNQDEPHK"), ("mut_", "FWY")], 0.25)

    # Two units: a little extra loss for dense aromatic/arginine hot spots.
    hotspot = {"sasa_buried_A2": 1.0 / 120.0,
               "partner_atoms_5A": 1.0 / 35.0,
               "sasa_bound_A2": -1.0 / 800.0}
    gate_loss(hotspot, -1.15, all_mut,
              [("wt_", "FWYR"), ("mut_", "AGSCTDENQP")], 0.55)

    # No global offset: a substitution outside the interface defaults to zero.
    # Temperature alone supplies neither an enthalpy nor an entropy change.
    # Interface size and the broader 8-A contact count add no independent
    # mechanistic evidence here, so those columns intentionally stay zero.
    return {"W0": np.zeros((1, len(features)), dtype=np.float64),
            "b": np.zeros(1, dtype=np.float64),
            "W1": np.stack(rows),
            "b1": np.asarray(biases, dtype=np.float64),
            "W2": np.asarray(outputs, dtype=np.float64)[None, :]}
