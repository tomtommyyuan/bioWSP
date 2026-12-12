import numpy as np


def build(features, classes):
    """A hand-specified exon-definition model; larger means better inclusion.

    The probability tables below are approximate biological priors, not fitted
    frequencies. No data, random numbers, files, or external services are used.
    The evaluator supplies the natural-minus-variant sign.
    """
    filters = []
    output = []

    def add(weight, bias, coefficient, start, end, pool="max"):
        filters.append({
            "weight": np.asarray(weight, dtype=np.float64).copy(),
            "bias": float(bias),
            "pool": pool,
            "start": int(start),
            "end": int(end),
        })
        output.append(float(coefficient))

    def lod(probabilities, strength=1.0):
        return strength * np.log2(np.asarray(probabilities, dtype=np.float64) / 0.25)

    def splice_site(weight, start, end, split, knee, coefficient):
        # s = 4 + PWM score: four bits for a canonical dinucleotide.
        # h(s) = relu(s-2) - 0.5*relu(s-knee) is monotone, with
        # reduced sensitivity to peripheral mutations in already strong sites.
        # A global maximum locates the site. Smaller, disjoint searches retain
        # some sensitivity when another motif masks the authentic weak site.
        for left, right, share in (
            (start, end, 0.70),
            (start, split, 0.30),
            (split, end, 0.30),
        ):
            add(weight, 4.0 - 2.0, coefficient * share, left, right)
            add(weight, 4.0 - knee, -0.5 * coefficient * share, left, right)

    # Major-spliceosome donor: exon -3,-2,-1 | intron +1,...,+6.
    # MAG|GTRAGT, including substantial costs at exon -1 and intron +5.
    donor = np.zeros((9, 4), dtype=np.float64)
    donor[0] = lod([0.35, 0.35, 0.20, 0.10])
    donor[1] = lod([0.65, 0.10, 0.15, 0.10])
    donor[2] = lod([0.08, 0.035, 0.85, 0.035])
    donor[3] = [-24.0, -24.0, 0.0, -24.0]  # Obligatory +1 G.
    donor[4] = [-24.0, -4.0, -24.0, 0.0]   # GT preferred; GC is possible.
    donor[5] = lod([0.58, 0.04, 0.34, 0.04])
    donor[6] = lod([0.68, 0.07, 0.12, 0.13])
    donor[7] = lod([0.08, 0.04, 0.82, 0.06])
    donor[8] = lod([0.18, 0.12, 0.20, 0.50])
    # The first intronic G is at 100..141, so the filter starts at 97..138.
    splice_site(donor, 97, 139, 118, knee=8.0, coefficient=1.0)

    # Acceptor: intron -20,...,-1 | first exonic nucleotide.
    # A distributed pyrimidine tract helps distinguish the real YAG|R site
    # from chance AGs. Its per-base effect is weaker than that of core bases.
    acceptor = np.zeros((21, 4), dtype=np.float64)
    for j in range(17):  # Coordinates -20 through -4.
        offset = j - 20
        if offset <= -16:
            acceptor[j] = lod([0.18, 0.27, 0.13, 0.42], 0.45)
        elif offset <= -10:
            acceptor[j] = lod([0.12, 0.30, 0.10, 0.48], 0.55)
        elif offset <= -5:
            acceptor[j] = lod([0.08, 0.32, 0.08, 0.52], 0.65)
        else:
            acceptor[j] = lod([0.22, 0.30, 0.18, 0.30], 0.60)
    acceptor[17] = lod([0.035, 0.67, 0.015, 0.28])  # -3: Y, especially C.
    acceptor[18] = [0.0, -24.0, -24.0, -24.0]     # -2: A.
    acceptor[19] = [-24.0, -24.0, 0.0, -24.0]     # -1: G.
    acceptor[20] = lod([0.25, 0.15, 0.50, 0.10], 0.55)
    # Exon first base 41..81 gives filter starts 21..61, inclusive.
    splice_site(acceptor, 21, 62, 42, knee=8.0, coefficient=1.0)

    # Strong competing sites in the central exon can remove part of the exon.
    # These core-site coordinates exclude every possible authentic boundary.
    # Thresholds are higher than for authentic sites: weak matches are common.
    add(donor, 4.0 - 7.0, -0.50, 82, 97)
    add(acceptor, 4.0 - 8.0, -0.40, 64, 80)

    alphabet = "ACGT"
    iupac = {
        "A": "A", "C": "C", "G": "G", "T": "T",
        "R": "AG", "Y": "CT", "S": "CG", "W": "AT",
        "N": "ACGT",
    }

    def motif_weight(motif, penalties=None):
        if penalties is None:
            penalties = [1.0] * len(motif)
        return np.asarray([
            [0.0 if base in iupac[code] else -penalty for base in alphabet]
            for code, penalty in zip(motif, penalties)
        ], dtype=np.float64)

    # Degenerate human branchpoint YNYTRAY. The branch A and preceding T
    # dominate; the surrounding pyrimidines are preferences, not hard gates.
    # Two upstream searches allow some redundancy. Their total influence is
    # deliberately small because the branchpoint-to-acceptor distance is unknown.
    branch = motif_weight("YNYTRAY", [0.25, 0.0, 0.50, 2.0, 0.15, 2.0, 0.30])
    add(branch, 1.0, 0.25, 0, 29)
    add(branch, 1.0, 0.25, 29, 57)

    # Broad enhancer/silencer families. Signs describe their usual EXONIC
    # effects, not universal activities of their cognate RNA-binding proteins.
    # Purine-rich SR/Tra2 sites, a more specific SRSF1-like motif, SRSF2's
    # SSNG, and a weak C-rich SR feature provide complementary ESE signals.
    # Silencers cover hnRNP A1, G runs, UG repeats, PTB-like pyrimidine motifs,
    # and CA repeats. Correlated/short motifs receive smaller coefficients.
    # Each tuple is (IUPAC pattern, effect per perfect hit, mismatch allowance).
    motifs = (
        ("GAAGAR",  0.38, 0.15),
        ("RGAAGA",  0.30, 0.15),
        ("GARGAR",  0.24, 0.15),
        ("RGAGGA",  0.30, 0.15),
        ("GGARGA",  0.26, 0.15),
        ("CAGAC",   0.30, 0.00),
        ("CAGAR",   0.18, 0.00),
        ("SRSASGA", 0.25, 0.15),
        ("SSNG",    0.12, 0.00),
        ("CNYC",    0.10, 0.00),
        ("TAGGGW", -0.60, 0.00),
        ("TAGG",   -0.17, 0.00),
        ("GGGG",   -0.22, 0.00),
        ("TGTGTG", -0.22, 0.00),
        ("YTCYY",  -0.20, 0.00),
        ("CACACA", -0.18, 0.00),
    )

    # Nested bands approximate the probability that a motif is in the exon:
    # possible exon span, central 60 bases, and central 30 bases. Contributions
    # add, so a central hit has full weight, a middle hit 0.65, an outer hit 0.20.
    # Mean pooling, rescaled by the number of starts, counts local occurrences;
    # a mutation still matters when another copy of an enhancer is present.
    for motif, effect, allowance in motifs:
        weight = motif_weight(motif)
        bias = 1.0 + allowance
        for left, right, share in (
            (41, 140, 0.20),
            (61, 120, 0.45),
            (76, 105, 0.35),
        ):
            end = right - len(motif) + 2
            coefficient = effect * share * (end - left) / bias
            add(weight, bias, coefficient, left, end, pool="mean")

    return {
        "filters": filters,
        "V": np.asarray([output], dtype=np.float64),
        "b": np.zeros(1, dtype=np.float64),
    }
