import numpy as np


def build(features, classes):
    """Hand-specified sequence propensities and local structural motifs.

    There is no estimation, training, data access, or randomness here. The
    propensity tables are the conventional Chou--Fasman values. Context lengths,
    motif strengths, and hydrophobicities are deliberately modest hand choices.
    Columns follow ACDEFGHIKLMNPQRSTVWY; rows follow helix, strand, coil.
    """
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    if list(classes) != ["helix", "strand", "coil"]:
        raise ValueError("Expected classes in helix, strand, coil order")
    index = {aa: i for i, aa in enumerate(alphabet)}
    filters, outputs = [], []

    def add(weight, bias, output, pool="none", window=1):
        filters.append({
            "weight": np.asarray(weight, dtype=np.float64),
            "bias": float(bias),
            "pool": pool,
            "window": int(window),
        })
        outputs.append(np.asarray(output, dtype=np.float64))

    def letters(chars):
        return np.array([float(aa in chars) for aa in alphabet])

    # Familiar whole-protein amino-acid frequencies, used only to put the
    # published relative propensities on a common probability scale.
    background = np.array([
        .0825, .0137, .0545, .0675, .0386, .0707, .0227, .0596,
        .0584, .0966, .0242, .0406, .0470, .0393, .0553, .0656,
        .0534, .0687, .0108, .0292,
    ])
    background /= background.sum()
    alpha = np.array([
        1.42, .70, 1.01, 1.51, 1.13, .57, 1.00, 1.08, 1.16, 1.21,
        1.45, .67, .57, 1.11, .98, .77, .83, 1.06, 1.08, .69,
    ])
    beta = np.array([
        .83, 1.19, .54, .37, 1.38, .75, .87, 1.60, .74, 1.30,
        1.05, .89, .55, 1.10, .93, .75, 1.19, 1.70, 1.37, 1.47,
    ])
    alpha /= background @ alpha
    beta /= background @ beta

    # The task supplies these residue priors. Coil includes 3-10 helices and
    # all other non-H/non-E/non-B states, so it is the complementary class;
    # a beta-turn propensity alone would not describe it.
    prior = np.array([.318, .216, .466])
    coil = (1.0 - prior[0] * alpha - prior[1] * beta) / prior[2]
    propensity = np.stack([alpha, beta, coil])

    # A fixed, reversible three-state context model. A helix typically lasts
    # about ten residues, a strand about five. Direct H/E contacts are rare.
    # Detailed balance fixes the coil transitions from the stated priors.
    transition = np.zeros((3, 3))
    transition[0, 1] = .005
    transition[1, 0] = prior[0] * transition[0, 1] / prior[1]
    transition[0, 2] = .10 - transition[0, 1]
    transition[1, 2] = .20 - transition[1, 0]
    transition[2, 0] = prior[0] * transition[0, 2] / prior[2]
    transition[2, 1] = prior[1] * transition[1, 2] / prior[2]
    for state in range(3):
        transition[state, state] = 1.0 - transition[state].sum()

    # Temper distant evidence because nearby observations share uncertain
    # structural context. These constants are a smooth hand-chosen taper.
    reliability = np.array([1., .85, .75, .66, .57, .49,
                            .42, .35, .29, .23, .17])
    contextual = [propensity]
    for distance in range(1, len(reliability)):
        contextual.append(transition @ contextual[-1])
    intercept = np.log(prior)
    for state in range(3):
        weight = np.array([
            reliability[abs(offset)] * np.log(contextual[abs(offset)][state])
            for offset in range(-10, 11)
        ])
        # Shift the whole linear filter above zero, including for padding or
        # missing letters, then exactly cancel that shift in the output bias.
        shift = 1.0 - np.minimum(weight.min(axis=1), 0.0).sum()
        output = np.zeros(3)
        output[state] = 1.0
        add(weight, shift, output)
        intercept[state] -= shift

    # Cooperative support: several compatible residues are more persuasive
    # than an isolated former. Proline and glycine oppose alpha nucleation.
    helix_former = (letters("AEKLMQ") + .45 * letters("FIRVW")
                    - 1.50 * letters("P") - .65 * letters("G"))
    strand_former = (letters("FILVWY") + .65 * letters("CT")
                     + .30 * letters("MQ") - letters("P")
                     - .35 * letters("GD"))
    add(np.tile(helix_former, (6, 1)), -3.5, [.22, -.025, 0.], "mean", 5)
    add(np.tile(strand_former, (5, 1)), -2.6, [-.025, .24, 0.], "mean", 3)

    # Proline is especially disruptive at the scored residue. A proline
    # ahead of it is a stronger alpha stop signal than one behind it, since
    # a new helix can start immediately after a proline-containing turn.
    weight = np.zeros((9, 20))
    weight[:, index["P"]] = [0., .03, .06, .14, 1.10, .40, .22, .10, .04]
    add(weight, 0., [-1., 0., 0.])
    weight = np.zeros((5, 20))
    weight[:, index["P"]] = [0., .12, .95, .15, 0.]
    add(weight, 0., [0., -1., 0.])

    # The nonlinear thresholds distinguish clusters from an isolated glycine
    # or a single polar residue, which can occur in a regular structure.
    flexible = letters("P") + .60 * letters("G")
    add(np.tile(flexible, (5, 1)), -1.15, [-.45, -.25, .20], "mean", 3)
    turn_rich = (letters("GP") + .85 * letters("N")
                 + .65 * letters("D") + .55 * letters("S")
                 + .15 * letters("T"))
    add(np.tile(turn_rich, (5, 1)), -2.4, [-.20, -.15, .20], "mean", 3)

    def pair(first, second, separation, output, pool="max", window=3):
        # Each binary indicator is at most one: ReLU(u+v-1) is an exact AND.
        # Always use an odd width and place the pair near the middle.
        width = separation + 1
        if width % 2 == 0:
            width += 1
        weight = np.zeros((width, 20))
        weight[0] = letters(first)
        weight[separation] = letters(second)
        add(weight, -1., output, pool, window)

    # Short turn motifs; pooling gives the neighboring turn residues a small
    # bonus as well. These are soft cues, never forced structure assignments.
    pair("P", "G", 1, [-.30, -.30, .35])
    pair("G", "P", 1, [-.25, -.25, .30])
    pair("DNST", "G", 1, [-.12, -.16, .18])
    pair("G", "DNST", 1, [-.08, -.10, .12])
    pair("DNST", "P", 1, [-.15, -.18, .20])
    pair("P", "DNST", 1, [-.08, -.15, .16])
    pair("G", "G", 2, [-.16, -.16, .23])
    pair("P", "P", 3, [-.35, -.12, .30])

    # Signed hydrophobicity is intentionally qualitative. In particular,
    # aromatics are treated as hydrophobic, and Thr as only weakly polar.
    hydrophobicity = np.array([
        .25, .50, -.90, -.80, 1., -.30, -.20, 1., -1., 1.,
        .80, -.70, -.50, -.60, -1., -.50, -.15, 1., 1., .75,
    ])

    def periodic(width, angle, phases, threshold, output):
        offsets = np.arange(width) - width // 2
        taper = 1.0 - np.abs(offsets) / (width // 2 + 1.0)
        for phase in phases:
            carrier = np.cos(angle * offsets + phase)
            # Remove the constant component so hydrophobic composition by
            # itself cannot masquerade as an amphipathic periodic pattern.
            carrier -= np.sum(taper * carrier) / taper.sum()
            profile = taper * carrier / taper.sum()
            weight = profile[:, None] * hydrophobicity[None, :]
            add(weight, -threshold, output, "mean", 3)

    # Alpha helices turn about 100 degrees per residue. Four rectified phases
    # approximate a phase-independent hydrophobic moment without a square.
    periodic(11, 5.0 * np.pi / 9.0, [0., np.pi / 2., np.pi, 3. * np.pi / 2.],
             .20, [1.15, -.10, 0.])
    # Beta side chains alternate faces. Two signs detect either face, and
    # the two widths cover both short strands and longer exposed strands.
    periodic(5, np.pi, [0., np.pi], .30, [-.05, .45, 0.])
    periodic(7, np.pi, [0., np.pi], .28, [-.05, .50, 0.])

    # Opposite charges three/four positions apart can stabilize a helix.
    # They receive only a small bonus because the same pair may occur by chance.
    for separation in (3, 4):
        pair("DE", "KR", separation, [.22, -.04, 0.], "mean", 3)
        pair("KR", "DE", separation, [.22, -.04, 0.], "mean", 3)
    pair("FWY", "FWY", 2, [-.03, .18, 0.], "mean", 3)
    pair("IVT", "IVT", 2, [-.03, .15, 0.], "mean", 3)

    # Context-dependent helix caps sharpen a compositional boundary without
    # treating every N/D/S/T or glycine as a compulsory break.
    support = np.maximum(helix_former, 0.)
    ncap = letters("DNST") + .60 * letters("G")
    weight = np.zeros((9, 20))
    weight[4] = ncap
    weight[5:9] = .25 * support
    add(weight, -1.5, [-.20, 0., .30])
    weight = np.zeros((9, 20))
    weight[3] = ncap
    weight[4:8] = .25 * support
    add(weight, -1.5, [.25, -.04, 0.])
    weight = np.zeros((9, 20))
    weight[4] = letters("G")
    weight[0:4] = .25 * support
    add(weight, -1.5, [-.25, 0., .30])
    weight = np.zeros((9, 20))
    weight[5] = letters("G")
    weight[1:5] = .25 * support
    add(weight, -1.5, [.20, -.03, 0.])

    return {"filters": filters, "V": np.column_stack(outputs), "b": intercept}
