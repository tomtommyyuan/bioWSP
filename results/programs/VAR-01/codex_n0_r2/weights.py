"""Hand-written exon-recognition model; no learned parameters or external inputs."""

import numpy as np


def build(features, classes):
    filters = []
    coefficients = []

    def add(weight, bias, coefficient, start, end, pool="max"):
        filters.append(
            {
                "weight": np.asarray(weight, dtype=np.float64).copy(),
                "bias": float(bias),
                "pool": pool,
                "start": int(start),
                "end": int(end),
            }
        )
        coefficients.append(float(coefficient))

    def lod(rows):
        # These are deliberately rounded biological priors, not fitted PWMs.
        p = np.asarray(rows, dtype=np.float64)
        p = p / p.sum(axis=1, keepdims=True)
        return np.log2(4.0 * p)

    # U1 recognition: three exonic bases and six intronic bases, CAG|GTRAGT.
    # Columns everywhere in this file are A, C, G, T.
    donor = lod(
        [
            [0.35, 0.35, 0.19, 0.11],  # -3
            [0.60, 0.13, 0.13, 0.14],  # -2
            [0.10, 0.03, 0.80, 0.07],  # -1
            [0.001, 0.001, 0.997, 0.001],  # +1
            [0.002, 0.014, 0.002, 0.982],  # +2; allow a weak GC donor
            [0.56, 0.03, 0.36, 0.05],  # +3
            [0.68, 0.08, 0.12, 0.12],  # +4
            [0.09, 0.04, 0.78, 0.09],  # +5
            [0.16, 0.17, 0.17, 0.50],  # +6
        ]
    )
    donor[3, [0, 1, 3]] = -12.0
    donor[4, [0, 2]] = -10.0

    # U2AF recognition: -20 through +3. The distributed tract is weaker
    # per base than the terminal YAG. U is preferred to C in the tract.
    acceptor = lod(
        [[0.18, 0.29, 0.15, 0.38]] * 4
        + [[0.11, 0.30, 0.09, 0.50]] * 11
        + [
            [0.10, 0.30, 0.07, 0.53],  # -5
            [0.23, 0.27, 0.20, 0.30],  # -4
            [0.035, 0.670, 0.015, 0.280],  # -3
            [0.997, 0.001, 0.001, 0.001],  # -2: A
            [0.001, 0.001, 0.997, 0.001],  # -1: G
            [0.24, 0.14, 0.48, 0.14],  # first exon base
            [0.26, 0.24, 0.26, 0.24],
            [0.26, 0.23, 0.25, 0.26],
        ]
    )
    acceptor[:4] *= 0.40
    acceptor[4:15] *= 0.55
    acceptor[15] *= 0.65
    acceptor[16] *= 0.50
    acceptor[21] *= 0.50
    acceptor[22] *= 0.30
    acceptor[18, [1, 2, 3]] = -14.0
    acceptor[19, [0, 1, 3]] = -14.0

    def site_bank(weight, cuts, low, high, scale, flatten):
        # The global maximum finds the likely site. Summed maxima in four
        # disjoint subranges retain evidence hidden by a distant decoy.
        # Subtracting a higher-threshold ReLU reduces sensitivity to small
        # changes at exceptionally strong sites, while remaining monotone.
        ranges = [(cuts[0], cuts[-1], 0.60)]
        ranges += [(a, b, 0.40) for a, b in zip(cuts[:-1], cuts[1:])]
        for start, end, share in ranges:
            add(weight, -low, scale * share, start, end)
            add(weight, -high, -scale * share * flatten, start, end)

    # Starts refer to the left edge of the convolution, not to the GT/AG.
    # The slight endpoint margins accommodate the stated boundary ranges.
    site_bank(donor, [96, 108, 119, 130, 141], 2.5, 9.5, 1.0, 0.30)
    site_bank(acceptor, [20, 31, 42, 53, 63], 2.8, 10.5, 0.95, 0.25)

    # Branchpoint support coupled to an acceptor within the 32-base limit.
    # These three offsets cover a few common branchpoint distances. Their
    # small coefficients reflect the many alternative branchpoints that a
    # short, fixed-width convolution cannot represent.
    for distance in (22, 25, 28):
        weight = np.zeros((32, 4), dtype=np.float64)
        weight[11:32] = 0.35 * acceptor[:21]
        weight[29, [1, 2, 3]] = -14.0
        weight[30, [0, 1, 3]] = -14.0
        branch_a = 31 - distance
        # Y T N A Y, with the fourth position being the branch adenosine.
        weight[branch_a - 3] += [-0.35, 0.35, -0.35, 0.35]
        weight[branch_a - 2] += [-0.60, -0.60, -0.60, 1.20]
        weight[branch_a] += [2.30, -2.30, -2.30, -2.30]
        weight[branch_a + 1] += [-0.35, 0.35, -0.35, 0.35]
        add(weight, -3.5, 0.18, 9, 52)

    # Strong new splice sites in the always-exonic core can compete with
    # the intended junctions. Both the strongest site and additional strong
    # candidates contribute. Only their internal dinucleotides are targeted.
    add(donor, -5.5, -0.45, 78, 96)
    add(donor, -7.0, -0.12 * (96 - 78), 78, 96, "mean")
    add(acceptor, -6.0, -0.40, 63, 79)
    add(acceptor, -7.5, -0.10 * (79 - 63), 63, 79, "mean")

    alphabet = {
        "A": "A", "C": "C", "G": "G", "T": "T",
        "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "N": "ACGT",
    }

    def motif(pattern):
        # An exact IUPAC match has activation 1; any mismatch has activation
        # 0. N positions are neutral. Overlapping occurrences are retained.
        weight = np.zeros((len(pattern), 4), dtype=np.float64)
        informative = 0
        for j, code in enumerate(pattern):
            if code != "N":
                informative += 1
                for base in alphabet[code]:
                    weight[j, "ACGT".index(base)] = 1.0
        return weight, 1.0 - informative

    def count_motif(pattern, coefficient, left, right):
        weight, bias = motif(pattern)
        end = right - len(pattern) + 1
        # Convert the required mean pooling into a weighted occurrence count.
        add(weight, bias, coefficient * (end - left), left, end, "mean")

    regulatory = [
        # Purine-rich enhancers and approximate SR-protein recognition motifs.
        ("GAAR", 0.20),
        ("GARGAR", 0.42),
        ("SRSASGA", 0.50),
        ("SSNG", 0.14),
        ("CNYC", 0.14),
        ("GGA", 0.18),
        # hnRNP A1, exonic G runs, PTBP, and UG-rich silencer motifs.
        ("TAGG", -0.60),
        ("GGG", -0.24),
        ("TCTT", -0.28),
        ("TGTGT", -0.22),
    ]
    for pattern, coefficient in regulatory:
        # Nested windows approximate the probability of a position being in
        # the exon. A central occurrence has total weight 1, middle 0.65,
        # and outer 0.20. A motif must fit completely inside each window.
        for left, right, share in (
            (41, 141, 0.20),
            (61, 120, 0.45),
            (81, 99, 0.35),
        ):
            count_motif(pattern, coefficient * share, left, right)

    # Positions outside the possible exon support a few positional rules:
    # downstream RBFOX and G runs can enhance inclusion; upstream RBFOX
    # and nearby hnRNP A1 motifs can repress it.
    count_motif("TGCATG", 0.45, 141, 170)
    count_motif("TGCATG", -0.30, 0, 41)
    count_motif("GGG", 0.12, 141, 170)
    count_motif("TAGG", -0.28, 141, 170)
    count_motif("TAGG", -0.22, 0, 41)

    return {
        "filters": filters,
        "V": np.asarray([coefficients], dtype=np.float64),
        "b": np.zeros(1, dtype=np.float64),
    }
