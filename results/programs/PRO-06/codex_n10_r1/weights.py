"""Hand-written sequence rules for three-state secondary structure.

There is no learned parameter, sequence lookup, or data access in this module.
"""

import numpy as np

AA = 'ACDEFGHIKLMNPQRSTVWY'

# Classical structure propensities (Williams-type scale), written explicitly
# in the specified input order. In particular, Arg/Gln favor helices and
# Asn/Asp disfavor sheets; beta-branched Val/Ile favor sheets.
HELIX = np.array([1.41, .66, .99, 1.59, 1.16, .43, 1.05, 1.09,
                  1.23, 1.34, 1.30, .76, .34, 1.27, 1.21, .57,
                  .76, .90, 1.02, .74])
STRAND = np.array([.72, 1.40, .39, .52, 1.33, .58, .80, 1.67,
                   .69, 1.22, 1.14, .48, .31, .98, .84, .96,
                   1.17, 1.87, 1.35, 1.45])
PRIOR = np.array([.318, .216, .466])


def build(features, classes):
    assert features is None
    assert list(classes) == ['helix', 'strand', 'coil']
    filters, output = [], []
    # Short strands provide less cumulative evidence than long helices.
    # Modest fixed score allowances keep weak strand signals competitive.
    bias = np.log(PRIOR) + np.array([.15, .35, 0.])

    def add(weight, offset, votes, pool='none', window=1):
        filters.append(dict(weight=np.asarray(weight, dtype=float).tolist(),
                            bias=float(offset), pool=pool, window=window))
        output.append(votes)

    def linear(weight, votes, pool='none', window=1):
        # A positive offset makes ReLU an exact linear operation, including
        # at padded ends; its contribution is cancelled in the output bias.
        offset = float(np.abs(weight).max(axis=1).sum() + 1.)
        add(weight, offset, votes, pool=pool, window=window)
        bias[:] -= offset * np.asarray(votes)

    coil = (1. - PRIOR[0] * HELIX - PRIOR[1] * STRAND) / PRIOR[2]
    propensities = [HELIX, STRAND, coil]
    # Structure is persistent along a chain. Helices have longer typical
    # runs than strands; loops have weaker long-range sequence evidence.
    for state, (propensity, decay) in enumerate(zip(propensities, [5., 4., 1.5])):
        rows = []
        radius = 10 if state == 0 else 8
        for distance in range(-radius, radius + 1):
            correlation = np.exp(-abs(distance) / decay)
            evidence = np.log(1. + correlation * (propensity - 1.))
            rows.append(evidence * (1. if distance == 0 else .65))
        votes = [0., 0., 0.]
        votes[state] = 1.
        # Adjacent backbone states are correlated. Pooling suppresses an
        # isolated one-residue interruption while explicit turn/Pro rules
        # below preserve sequence evidence for a genuine interruption.
        linear(np.array(rows), votes, pool='mean', window=3)

    # Proline interrupts the backbone hydrogen-bond pattern. Its effect is
    # strongest within an existing helix, weaker on its N-terminal side.
    weight = np.zeros((9, 20))
    weight[:, AA.index('P')] = [0., .05, .10, .15, .55, .60, .50, .35, .15]
    add(weight, 0., [-1., -.35, .10])

    # Alternation between buried and exposed residues occurs every two
    # positions in a strand, and approximately every 3.6 in an alpha helix.
    # Several phases make the helix detector independent of face direction.
    hydrophobic = np.array([.3, .7, -.8, -.8, 1., -.1, -.2, 1.,
                            -.8, 1., .8, -.7, -.5, -.7, -.8, -.4,
                            0., 1., 1., .8])
    for phase in np.arange(6) * (2. * np.pi / 6.):
        wave = np.cos(np.arange(-5, 6) * (2. * np.pi / 3.6) + phase)
        wave -= wave.mean()
        weight = wave[:, None] * hydrophobic[None, :]
        weight[:, AA.index('P')] -= .40
        weight[:, AA.index('G')] -= .15
        add(weight, -1.5, [.20, 0., 0.], pool='mean', window=3)
    for phase in [-1., 1.]:
        wave = phase * (-1.) ** np.arange(7)
        wave -= wave.mean()
        weight = wave[:, None] * hydrophobic[None, :]
        weight[:, AA.index('P')] -= .40
        weight[:, AA.index('G')] -= .20
        add(weight, -1.2, [0., .30, 0.], pool='mean', window=3)

    # A concentrated patch of sheet-prone residues is stronger evidence
    # than a single isolated Ile/Val/aromatic residue.
    weight = np.tile(STRAND - 1., (5, 1))
    add(weight, -.70, [0., .35, 0.], pool='mean', window=3)

    # Polar N caps can hydrogen-bond to the first turn of a helix. Reward
    # a cap only when its following six residues also favor a helix.
    for cap_position, votes in [(0, [-.20, 0., .20]),
                                 (-1, [.30, 0., 0.]),
                                 (-2, [.20, 0., 0.])]:
        weight = np.zeros((17, 20))
        for aa in 'NDSTGP':
            weight[8 + cap_position, AA.index(aa)] = 3.
        for offset in range(1, 7):
            weight[8 + cap_position + offset] = HELIX - 1.
        add(weight, -3.4, votes)

    # Classical positional beta-turn factors distinguish the two interior
    # turn residues: Pro often occupies i+1 and Gly/Asn/Asp occupy i+2.
    turn = np.array([
        [.060, .149, .147, .056, .059, .102, .140, .043, .055, .061,
         .068, .161, .102, .074, .070, .120, .086, .062, .077, .082],
        [.076, .050, .110, .060, .041, .085, .047, .034, .115, .025,
         .082, .083, .301, .098, .106, .139, .108, .048, .013, .065],
        [.035, .117, .179, .077, .065, .190, .093, .013, .072, .036,
         .014, .191, .034, .037, .099, .125, .065, .028, .064, .114],
        [.058, .128, .081, .064, .065, .152, .054, .056, .095, .070,
         .055, .091, .068, .098, .085, .106, .079, .053, .167, .125],
    ])
    for start in [0, 1]:
        weight = np.zeros((5, 20))
        weight[start:start + 4] = np.log(turn / .08)
        add(weight, -np.log(.0002 / .08 ** 4), [0., 0., .30])

    # Chain ends cannot complete as many backbone hydrogen bonds.
    for side in [-1, 1]:
        weight = np.zeros((7, 20))
        for offset in [1, 2, 3]:
            weight[3 + side * offset] = -1.
        add(weight, 3., [-.10, -.15, .10])

    # Broad composition supplies a weak domain-context preference between
    # helices and sheets. Center it using standard amino-acid abundances,
    # rather than allowing the relative sizes of the propensity scales to
    # give every sequence the same preference.
    abundance = np.array([.0825, .0138, .0545, .0675, .0386, .0707,
                          .0227, .0596, .0584, .0966, .0242, .0406,
                          .0470, .0393, .0553, .0656, .0534, .0687,
                          .0108, .0292])
    contrast = np.log(HELIX / STRAND)
    contrast -= np.dot(abundance, contrast) / abundance.sum()
    linear(contrast[None, :], [.75, -.75, 0.], pool='mean', window=65)

    return dict(filters=filters, V=np.array(output).T.tolist(), b=bias.tolist())
