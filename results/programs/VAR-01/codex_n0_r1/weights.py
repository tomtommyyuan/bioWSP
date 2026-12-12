import numpy as np


def build(features, classes):
    """Hand-specified exon recognition; larger scores mean better inclusion.

    The preferences below are qualitative biological priors, not estimates
    from this assay. No examples, files, randomness, or fitting enter build.
    """
    filters = []
    readout = []

    def add(weight, bias, start, end, value, pool="max"):
        weight = np.asarray(weight, dtype=np.float64)
        filters.append({"weight": weight, "bias": float(bias),
                        "start": int(start), "end": int(end), "pool": pool})
        # A mean with this readout implements a sum of motif evidence.
        readout.append(float(value) * (end - start if pool == "mean" else 1))

    def odds(a, c, g, t):
        return np.log2(4.0 * np.array([a, c, g, t], dtype=np.float64))

    # U1 recognition: positions -3,-2,-1 | +1,...,+6.
    # The canonical dinucleotide has a larger mismatch cost than its flanks.
    # GC donors remain possible, with a penalty relative to GT donors.
    donor = np.array([
        odds(.30, .35, .23, .12),
        odds(.60, .12, .14, .14),
        odds(.10, .04, .78, .08),
        [-9.0, -9.0, 3.5, -9.0],
        [-7.0, -.5, -7.0, 3.0],
        odds(.57, .05, .33, .05),
        odds(.65, .08, .12, .15),
        odds(.10, .05, .78, .07),
        odds(.17, .18, .20, .45),
    ])
    # Downstream intron length 30..71 places its first base at 99..140.
    add(donor, -3.0, 96, 138, 1.10)
    add(donor, -8.0, 96, 138, .28, "mean")
    # Weak regional terms reduce masking by a distant, unchanged decoy.
    add(donor, -7.0, 96, 117, .10)
    add(donor, -7.0, 117, 138, .10)

    def acceptor(upstream):
        rows = []
        for position in range(-upstream, 0):
            if position < -20:
                row = odds(.18, .26, .16, .40)
            elif position < -13:
                row = odds(.12, .30, .12, .46)
            elif position < -5:
                row = odds(.08, .32, .08, .52)
            elif position == -5:
                row = odds(.13, .36, .11, .40)
            elif position == -4:
                row = odds(.23, .30, .18, .29)
            elif position == -3:
                row = odds(.035, .68, .035, .25)
            elif position == -2:
                row = np.array([3.5, -9.0, -9.0, -9.0])
            else:
                row = np.array([-9.0, -9.0, 3.5, -9.0])
            # Tract recognition is distributed across many pyrimidines;
            # one substitution should weigh less than a core-site change.
            if position < -3:
                row = .40 * row
            rows.append(row)
        rows.extend([odds(.24, .16, .48, .12),
                     odds(.26, .25, .28, .21),
                     odds(.26, .22, .30, .22)])
        return np.asarray(rows)

    # U2AF recognition: a pyrimidine tract ending in YAG, then exon bases.
    # Different tract lengths accommodate natural variation in this signal.
    acc23 = acceptor(20)
    add(acc23, -3.0, 21, 62, .85)
    add(acceptor(9), -2.5, 32, 73, .30)
    add(acceptor(29), -3.0, 12, 53, .18)
    add(acc23, -10.0, 21, 62, .22, "mean")
    add(acc23, -9.0, 21, 42, .10)
    add(acc23, -9.0, 42, 62, .10)

    # Weak branch-point evidence, anchored to the same acceptor AG. The
    # 32-base receptive field permits branch As 18..30 bases upstream.
    # Each filter requires both an AG and an A in a plausible TNA context.
    for distance in range(18, 31):
        branch = np.zeros((32, 4), dtype=np.float64)
        branch[30] = [4.0, -12.0, -12.0, -12.0]
        branch[31] = [-12.0, -12.0, 4.0, -12.0]
        branch[32 - distance] = [4.0, -6.0, -6.0, -6.0]
        branch[30 - distance] = [-1.0, -1.0, -1.0, 1.0]
        branch[33 - distance] = [-.4, .4, -.4, .4]
        for position in range(-12, -3):
            branch[32 + position] = [-.5, .25, -.5, .25]
        branch[29] = [-1.5, .5, -1.5, .5]
        add(branch, -11.5, 9, 50, .065)

    alphabet = {"A": "A", "C": "C", "G": "G", "T": "T",
                "R": "AG", "Y": "CT", "S": "CG", "W": "AT",
                "N": "ACGT"}

    def motif(pattern, value, left=41, right=140):
        # Exact degenerate motif: activation 1 for a match, 0 otherwise.
        weight = np.full((len(pattern), 4), -1.0)
        for position, symbol in enumerate(pattern):
            for base in alphabet[symbol]:
                weight[position, "ACGT".index(base)] = 0.0
        add(weight, 1.0, left, right - len(pattern) + 1, value, "mean")

    # Small positive contributions from purine-rich SR-protein motifs and
    # representative SRSF2 (SSNG), SRSF3 (CNYC), and TRA2 (AGAA) preferences.
    # Overlapping matches allow clustered enhancers to contribute together.
    for pattern, value in (
        ("GAAGAA", .12), ("GAAGAG", .12),
        ("GAGGAA", .12), ("GAGGAG", .10),
        ("GGAGGA", .12), ("AAGAAG", .10),
        ("AGAAGA", .10), ("GAAGGA", .12),
        ("GGAAGA", .12), ("AGGAGA", .10),
        ("GACGAC", .09), ("GACGAG", .09),
        ("CAGGAC", .10), ("CAGGAG", .10),
        ("SSNG", .055), ("CNYC", .045), ("AGAA", .085),
    ):
        motif(pattern, value)

    # Repressive exon motifs: hnRNP A1, long G runs, CA repeats, and weak
    # position-dependent PTBP/RBFOX signals. These are deliberately smaller
    # than splice-site evidence because their effects depend on cell context.
    for pattern, value in (("TAGGGW", -.24), ("TAGG", -.10),
                           ("GGGG", -.12), ("CACACA", -.08),
                           ("TGCATG", -.10)):
        motif(pattern, value)
    # Only the shared exon interior gets pyrimidine-silencer penalties:
    # an upstream polypyrimidine tract is instead a positive acceptor signal.
    motif("TCTT", -.10, 81, 99)
    motif("TTCT", -.06, 81, 99)

    # Every permitted exon contains [81,99). Give enhancer observations
    # there more confidence than observations in the uncertain flanks.
    for pattern, value in (("AGAA", .08), ("GARGAR", .10),
                           ("SSNG", .04), ("CNYC", .03),
                           ("GGAGGA", .08)):
        motif(pattern, value, 81, 99)

    # Intronic G runs can assist exon definition. RBFOX has opposite effects
    # on the two sides of an exon; these windows are certainly intronic.
    motif("GGG", .045, 142, 170)
    motif("TGCATG", .08, 142, 170)
    motif("TGCATG", -.06, 0, 39)

    # A newly strong donor before the earliest real donor, or acceptor after
    # the latest real acceptor, can compete with correct exon recognition.
    # High thresholds keep these secondary terms focused on strong decoys.
    add(donor, -8.5, 41, 96, -.22)
    add(donor, -8.5, 41, 96, -.10, "mean")
    add(acc23, -10.0, 62, 119, -.22)
    add(acc23, -10.0, 62, 119, -.10, "mean")

    return {"filters": filters,
            "V": np.asarray([readout], dtype=np.float64),
            "b": np.zeros(1, dtype=np.float64)}
