"""A deterministic, hand-written recognizer for mammalian signal peptides."""

import numpy as np


def build(features, classes):
    aa = "ACDEFGHIKLMNPQRSTVWY"
    filters = []
    votes = []
    score_offset = -8.0

    def vector(values):
        return np.array([values.get(a, 0.0) for a in aa], dtype=float)

    # Signal-peptide cores favor Leu and Cys more than a generic
    # membrane-insertion scale would, and seldom favor Tyr or His.
    # Charges and helix-breaking proline interrupt the hydrophobic core.
    hydro = vector(dict(A=0.65, C=1.0, D=-1.7, E=-1.7, F=0.8,
                        G=-0.05, H=-0.9, I=0.7, K=-1.7, L=1.4,
                        M=0.8, N=-0.85, P=-1.0, Q=-0.85, R=-1.9,
                        S=-0.25, T=-0.2, V=0.85, W=0.5, Y=-0.1))
    small = vector(dict(A=1.0, C=0.75, G=0.9, S=0.85, T=0.45,
                        V=0.0, I=-0.4, L=-0.6, M=-0.4, F=-0.8,
                        W=-1.0, Y=-0.8, P=-1.2, D=-0.8, E=-0.8,
                        K=-1.2, R=-1.2, H=-0.6, N=-0.1, Q=-0.3))
    turn = vector(dict(A=0.35, C=0.25, D=0.1, E=0.1, F=-0.4,
                       G=0.55, H=0.0, I=-0.4, K=-0.5, L=-0.4,
                       M=-0.3, N=0.35, P=0.45, Q=0.25, R=-0.5,
                       S=0.55, T=0.45, V=-0.15, W=-0.4, Y=-0.25))
    minus_three = small.copy()
    minus_three[aa.index("V")] = 0.5
    minus_three[aa.index("I")] = 0.1
    minus_three[aa.index("T")] = 0.65
    # Cleavage normally ends the hydrophobic segment. A short downstream
    # window measures that boundary; basic tails do not get a polar bonus.
    boundary = -0.3 * hydro
    boundary[aa.index("K")] = -0.35
    boundary[aa.index("R")] = -0.45

    def add(weight, bias, start, end, vote, pool="max"):
        filters.append(dict(weight=np.asarray(weight, dtype=float),
                            bias=float(bias), pool=pool,
                            start=int(start), end=int(end)))
        votes.append(float(vote))

    # Overlapping lengths allow a short strong core or a longer weaker one.
    for width, cutoff, vote in [(8, 3.0, 0.65), (12, 4.0, 1.0),
                                (16, 4.0, 0.6)]:
        # A large constant keeps this branch linear even for weak cores.
        # Subtract it at the output so strong-core scores stay unchanged.
        add(np.tile(hydro, (width, 1)), 2.0 * width, 1, 31, vote)
        score_offset -= vote * (2.0 * width + cutoff)
        # Once a core is sufficiently hydrophobic, further hydrophobicity
        # mainly strengthens membrane anchoring rather than Sec targeting.
        add(np.tile(hydro, (width, 1)), -0.75 * width, 1, 31, -vote)

    # Core followed by a short polar c-region and the -3/-1 small-residue
    # cleavage signature. Each filter keeps these features in register.
    for core in (9, 12, 15):
        for gap in (3, 5, 7):
            cleavage = core + gap - 1
            width = core + gap + 4
            weight = np.zeros((width, 20))
            weight[:core] = hydro
            weight[core:cleavage + 1] = 0.6 * turn
            weight[cleavage - 2] += 1.0 * minus_three
            weight[cleavage] += 1.5 * small
            weight[cleavage + 1:] = boundary
            # Proline immediately after the scissile bond blocks cleavage.
            weight[cleavage + 1, aa.index("P")] -= 2.5
            add(weight, -(0.4 * core + 0.5), 2, 19,
                0.24 if core == 12 else 0.18)
            # Less common long signal peptides can place the same core and
            # cleavage pattern farther from the initiator methionine.
            add(weight, -(0.4 * core + 0.5), 19, 31,
                0.12 if core == 12 else 0.09)
            # A second, more cleavage-specific detector gives equal credit
            # to a convincing motif in short and long signal peptides.
            strict = weight.copy()
            strict[:core] *= 0.5
            strict[cleavage - 2] += 1.0 * minus_three
            strict[cleavage] += 1.5 * small
            add(strict, -(0.3 * core + 2.0), 2,
                min(31, 47 - core - gap), 0.25)
            # Discount a cleavage-like pattern that scores by itself,
            # without any contribution from the preceding core.
            cleavage_only = strict.copy()
            cleavage_only[:core] = 0.0
            add(cleavage_only, -(0.3 * core + 2.0), 2,
                min(31, 47 - core - gap), -0.25)

    # Earlier hydrophobic segments have a stronger signal-peptide prior.
    add(np.tile(hydro, (12, 1)), 24.0, 1, 10, 0.55)
    score_offset -= 0.55 * (24.0 + 4.0)
    add(np.tile(hydro, (12, 1)), -9.0, 1, 10, -0.55)
    # Persistent / late hydrophobicity is more typical of an uncleaved
    # signal anchor or a multipass membrane protein.
    add(np.tile(hydro, (21, 1)), -10.5, 1, 31, -0.8)
    add(np.tile(hydro, (27, 1)), -12.5, 1, 31, -0.5)
    add(np.tile(hydro, (15, 1)), -6.0, 22, 41, -0.65)
    add(np.tile(hydro, (15, 1)), -6.0, 40, 56, -0.35)

    # Basic residues at the amino terminus are compatible with Sec entry,
    # while a long Arg-rich presequence points toward mitochondrial import.
    basic = vector(dict(K=0.8, R=1.0))
    anchor = np.zeros((23, 20))
    anchor[:15] = 0.4 * hydro
    anchor[15:] = basic
    add(anchor, -6.0, 1, 31, -0.75)
    add(np.tile(basic, (5, 1)), 0.0, 1, 2, 0.15)
    add(np.tile(basic, (20, 1)), -3.0, 1, 2, -0.65)
    acid = vector(dict(D=1.0, E=1.0))
    add(np.tile(acid, (16, 1)), -1.0, 1, 2, -0.45)

    return dict(filters=filters,
                V=np.array([np.zeros(len(votes)), votes]),
                b=np.array([0.0, score_offset]))
