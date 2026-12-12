import numpy as np


def build(features, classes):
    """Hand-written local secondary-structure propensities; never fitted."""
    assert list(classes) == ['helix', 'strand', 'coil']
    amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
    # Classical Chou--Fasman relative alpha and beta propensities.
    alpha = np.array([1.42, .70, 1.01, 1.51, 1.13, .57, 1.00, 1.08,
                      1.16, 1.21, 1.45, .67, .57, 1.11, .98, .77,
                      .83, 1.06, 1.08, .69])
    beta = np.array([.83, 1.19, .54, .37, 1.38, .75, .87, 1.60,
                     .74, 1.30, 1.05, .89, .55, 1.10, .93, .75,
                     1.19, 1.70, 1.37, 1.47])
    prior = np.array([.318, .216, .466])
    coil = (1.0 - prior[0] * alpha - prior[1] * beta) / prior[2]
    filters, columns = [], []

    def add(weight, output, bias=0., pool='none', window=1):
        filters.append(dict(weight=np.asarray(weight, dtype=float),
                            bias=float(bias), pool=pool, window=window))
        columns.append(output)

    def linear(weight, output, pool='none', window=1):
        output = np.asarray(output, dtype=float)
        add(weight, output, pool=pool, window=window)
        add(-np.asarray(weight), -output, pool=pool, window=window)

    # Neighbour evidence is weaker than evidence at the residue itself.
    # Helices persist for more residues than most beta strands.
    alpha_kernel = np.array([.06, .10, .16, .22, .28, .34, .70,
                             .34, .28, .22, .16, .10, .06])
    beta_kernel = np.array([.10, .22, .40, .80, .40, .22, .10])
    linear(alpha_kernel[:, None] * np.log(alpha / coil), [1., 0., 0.],
           pool='mean', window=3)
    beta_local = np.log(beta / coil)
    beta_context = beta_local.copy()
    # Polar side chains can point into solvent without breaking a strand.
    # Keep their central propensities, but limit negative neighbour evidence.
    for aa in 'DEHKNQRS':
        index = amino_acids.index(aa)
        beta_context[index] = max(beta_context[index], -.25)
    beta_weight = beta_kernel[:, None] * beta_context
    beta_weight[3] = beta_kernel[3] * beta_local
    linear(beta_weight, [0., 1., 0.])

    # Proline lacks an amide hydrogen and constrains the backbone. A proline
    # just before a helix is much more tolerable than one inside it.
    proline = np.zeros((7, 20))
    proline[:, amino_acids.index('P')] = [.02, .06, .15, .65, .25, .12, .06]
    add(proline, [-1., -.45, 0.])

    # Beta nucleation: several beta-branched or aromatic residues in five
    # positions can support a short strand even with polar interruptions.
    beta_seed = np.array([0., .6, 0., -.4, .9, -.25, 0., 1., 0., .45,
                          .35, 0., -1., .25, 0., 0., .7, 1., .9, .9])
    add(np.tile(beta_seed, (5, 1)), [-.10, .50, 0.], bias=-2.4,
        pool='max', window=5)

    # Alternation of exposed polar and buried hydrophobic side chains is a
    # beta-sheet signature. Use both phases of a zero-mean period-two filter.
    hydrophobic = np.array([.3, .8, -.6, -.6, 1., 0., .1, 1., -.6, .9,
                            .8, -.4, -.4, -.4, -.6, -.2, .1, 1., 1., .9])
    alternating = np.array([1., -1., 1., -1., 1., -1., 1.])
    alternating = (alternating - alternating.mean()) / 4.
    for phase in (1., -1.):
        add(phase * alternating[:, None] * hydrophobic,
            [-.10, .70, 0.], bias=-.4, pool='mean', window=3)

    # Helix nucleation follows the classical four-formers-in-six rule, with
    # softer votes for Lys/Gln/Arg and strong vetoes for Pro/Gly.
    alpha_seed = np.array([1., -.25, 0., 1., .25, -1., .4, .25, .7, 1.,
                           1., -.4, -1.5, .7, .5, -.25, -.25, 0., 0., -.25])
    add(np.tile(alpha_seed, (6, 1)), [.35, -.05, 0.], bias=-3.,
        pool='max', window=5)

    # An alpha helix rotates about 100 degrees per residue. Four rectified
    # phases recognize a hydrophobic face without choosing an orientation.
    offsets = np.arange(-5, 6)
    taper = np.array([.4, .6, .8, 1., 1., 1., 1., 1., .8, .6, .4])
    for phase in (0., .5 * np.pi, np.pi, 1.5 * np.pi):
        face = np.cos(offsets * np.pi * 100. / 180. + phase)
        face = (face - np.sum(face * taper) / np.sum(taper)) * taper / 3.
        weight = face[:, None] * hydrophobic
        weight[:, amino_acids.index('P')] -= .20 * taper
        weight[:, amino_acids.index('G')] -= .05 * taper
        add(weight, [.45, -.10, 0.], bias=-.35, pool='mean', window=3)

    # Classical position-specific four-residue turn factors. The two middle
    # residues of a beta turn are coil in this task's DSSP reduction.
    turn_factors = np.array([
        [.060, .149, .147, .056, .059, .102, .140, .043, .055, .061,
         .068, .161, .102, .074, .070, .120, .086, .062, .077, .082],
        [.076, .050, .110, .060, .041, .085, .047, .034, .115, .025,
         .082, .083, .301, .098, .106, .139, .108, .048, .013, .065],
        [.035, .117, .179, .077, .065, .190, .093, .013, .072, .036,
         .014, .191, .034, .037, .099, .125, .065, .028, .064, .114],
        [.058, .128, .081, .064, .065, .152, .054, .056, .069, .070,
         .055, .091, .068, .098, .085, .106, .079, .053, .167, .125],
    ])
    for start in (0, 1):
        weight = np.zeros((5, 20))
        weight[start:start + 4] = np.log(turn_factors / .1)
        add(weight, [0., 0., .20], bias=np.log(1.e-4 / 7.5e-5))

    # Mild coil preference at a chain end, where complete regular-backbone
    # hydrogen-bond patterns are less common. Domain cuts need a weak rule.
    add(-np.ones((5, 20)), [0., 0., .15], bias=5.)

    return dict(filters=filters, V=np.asarray(columns, dtype=float).T,
                b=np.array([np.log(prior[0] / prior[2]),
                            np.log(prior[1] / prior[2]), 0.]))
