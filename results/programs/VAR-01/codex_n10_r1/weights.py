"""Hand-written, untrained sequence model of exon recognition.

The final model uses 53 filters with widths 4--32. All parameters are fixed
biological heuristics; build performs no fitting, file access, or other I/O.
"""

import numpy as np


def build_core(features, classes):
    filters = []
    coefficients = []

    def add(weight, bias, coefficient, start, end, pool="max"):
        filters.append(dict(weight=np.asarray(weight, dtype=float),
                            bias=float(bias), pool=pool, start=start, end=end))
        coefficients.append(float(coefficient))

    # A U2-type donor: three exonic bases followed by six intronic bases.
    # Scores encode MAG|GTRAGT. The invariant GT has the largest contribution.
    donor = np.array([
        [0.7, 0.8, -0.4, -0.4],
        [1.4, -0.7, -0.5, -0.7],
        [-0.7, -1.0, 1.8, -0.9],
        [-5.0, -5.0, 5.0, -5.0],
        [-5.0, -1.5, -5.0, 4.5],
        [1.5, -1.0, 0.6, -1.0],
        [1.4, -0.7, -0.6, -0.6],
        [-0.8, -0.9, 1.7, -0.7],
        [-0.5, -0.4, -0.7, 1.2],
    ])
    # Ensembling activation thresholds distinguishes strong sites while still
    # recognizing imperfect constitutive donors.
    add(donor, -8.0, 1.0, 97, 139)
    add(donor, -11.0, 0.6, 97, 139)

    # Acceptor recognition combines a pyrimidine tract with YAG|R. Use several
    # tract lengths because the branchpoint/tract geometry varies among exons.
    for length, coefficient in [(12, 0.55), (20, 0.8), (28, 0.55)]:
        weight = np.zeros((length + 3, 4))
        for j in range(length - 3):
            weight[j] = [-0.32, 0.24, -0.42, 0.30]
        weight[length - 3] = [-1.5, 0.8, -1.5, 0.9]
        weight[length - 2] = [5.0, -6.0, -6.0, -6.0]
        weight[length - 1] = [-6.0, -6.0, 5.0, -6.0]
        weight[length] = [0.35, -0.15, 0.65, -0.15]
        weight[length + 1] = [0.1, 0.05, 0.1, -0.1]
        # t + length is the first exonic base, between 41 and 81 inclusive.
        add(weight, -9.0, coefficient, 41 - length, 82 - length)

    # A more selective tract makes a nearby incidental AG less competitive.
    weight = np.zeros((25, 4))
    weight[:20] = [-0.45, 0.35, -0.65, 0.45]
    weight[20] = [-1.6, 0.8, -1.6, 1.0]
    weight[21] = [6.0, -8.0, -8.0, -8.0]
    weight[22] = [-8.0, -8.0, 6.0, -8.0]
    weight[23] = [0.3, -0.2, 0.6, -0.2]
    add(weight, -14.0, 0.6, 18, 59)

    return {"filters": filters,
            "V": np.asarray([coefficients], dtype=float),
            "b": np.zeros(1, dtype=float)}


def add_regulatory(model, broad=False, expanded=False):
    """SR-protein enhancers and hnRNP/PTBP silencers near the exon center."""
    filters = list(model["filters"])
    coefficients = list(model["V"][0])
    alphabet = "ACGT"
    codes = dict(zip(alphabet, alphabet))
    codes.update(R="AG", Y="CT", S="CG", W="AT", N="ACGT")

    def motif(sequence, coefficient, start=60, end=125):
        if broad:
            start, end = 41, 139
        # The hinge is an exact match indicator, averaged to count occurrences.
        weight = [[1.0 if base in codes[symbol] else 0.0
                   for base in alphabet] for symbol in sequence]
        filters.append(dict(weight=np.asarray(weight), bias=1.0-len(sequence),
                            pool="mean", start=start, end=end))
        coefficients.append(coefficient)

    # Purine-rich ESEs bound by SRSF1 and Tra2; overlapping motifs support
    # cooperative occupancy and allow graded losses after a point mutation.
    for sequence in ["GAAGAA", "AAGAAG", "GAAGAG", "GAGAAG", "GAGGAA",
                     "GGAGGA", "GGAGAA", "AGGAGA", "AAGGAA", "TGGAAG"]:
        motif(sequence, 2.0)
    for sequence in ["GAAG", "GARGAR", "CAGCAG", "GACGAC", "TACCTC"]:
        motif(sequence, 1.0)
    # Exonic silencers: hnRNP A1, G-rich hnRNP sites, and PTBP sites.
    for sequence, coefficient in [("TAGGGA", -3.0), ("TAGGGT", -3.0),
                                  ("TAGGG", -1.5), ("TATAGT", -2.0),
                                  ("GGGG", -0.7), ("CTCTCT", -1.5),
                                  ("TCTTCT", -1.0), ("GTAGTT", -1.0)]:
        motif(sequence, coefficient)
    if broad:
        # Purine-rich islands recruit multiple SR proteins. A six-base window
        # must have at least five purines before it contributes.
        filters.append(dict(weight=np.tile([1.0, -1.0, 1.0, -1.0], (6, 1)),
                            bias=-3.0, pool="mean", start=41, end=139))
        coefficients.append(0.5)
    if expanded:
        for sequence in ["GAAGGA", "GAGGAG", "GAGAGA", "AAGAGA", "AGAGAA",
                         "AAAGAA", "AAGAAA", "GAAAAG", "AGAAGA", "GAAAGG"]:
            motif(sequence, 1.5)
        # Additional SR recognition and the shorter core of hnRNP A1 motifs.
        for sequence, coefficient in [("SSNG", 0.3), ("CNYC", 0.3),
                                      ("TAGG", -1.0), ("TAGT", -1.0),
                                      ("TTAG", -0.5), ("GGGGT", -1.0)]:
            motif(sequence, coefficient)
    return dict(filters=filters, V=np.asarray([coefficients]), b=model["b"])


def build(features, classes):
    model = refine_acceptor(build_core(features, classes))
    model = add_boundary_enhancers(model)
    model = add_regulatory(add_cryptic_sites(model), broad=True, expanded=True)
    return cap_donor_strength(model)


def cap_donor_strength(model):
    # Above a near-consensus donor score, U1 recognition can saturate. Subtract
    # the remaining slope so modest weakening in this regime has less effect.
    filters = list(model["filters"])
    filters.append(dict(filters[0], bias=-16.0))
    coefficients = list(model["V"][0]) + [-1.6]
    return dict(filters=filters, V=np.asarray([coefficients]), b=model["b"])


def add_cryptic_sites(model):
    # The center is exonic across the permitted exon lengths. A new strong
    # donor or acceptor there can compete with full-length exon inclusion.
    filters = list(model["filters"])
    coefficients = list(model["V"][0])
    for index, start, end, bias, coefficient in [
        (0, 78, 97, -11.0, -0.5),
        (2, 70, 87, -10.0, -0.5),
    ]:
        filters.append(dict(model["filters"][index], start=start, end=end, bias=bias))
        coefficients.append(coefficient)
    return dict(filters=filters, V=np.asarray([coefficients]), b=model["b"])


def add_boundary_enhancers(model):
    # Compare each site's score with and without nearby exonic purine support.
    # Paired coefficients subtract the site-only response; this conditions the
    # weak enhancer signal on the presence and position of a plausible site.
    filters = list(model["filters"])
    coefficients = list(model["V"][0])
    donor = np.zeros((32, 4))
    donor[23:] = model["filters"][0]["weight"]
    donor_enhanced = donor.copy()
    donor_enhanced[:23] = [0.08, -0.08, 0.08, -0.10]
    for matrix, coefficient in [(donor, -0.5), (donor_enhanced, 0.5)]:
        filters.append(dict(weight=matrix, bias=-8.0, pool="max", start=74, end=116))
        coefficients.append(coefficient)
    acceptor = np.zeros((32, 4))
    acceptor[:15] = model["filters"][2]["weight"]
    acceptor_enhanced = acceptor.copy()
    acceptor_enhanced[15:] = [0.08, -0.08, 0.08, -0.10]
    for matrix, coefficient in [(acceptor, -0.5), (acceptor_enhanced, 0.5)]:
        filters.append(dict(weight=matrix, bias=-9.0, pool="max", start=29, end=70))
        coefficients.append(coefficient)
    return dict(filters=filters, V=np.asarray([coefficients]), b=model["b"])


def refine_acceptor(model):
    filters = list(model["filters"])
    for index, exon_offset in [(2, 12), (3, 20), (4, 28), (5, 23)]:
        matrix = filters[index]["weight"].copy()
        # C is especially favored immediately before AG, and the first
        # exonic G contributes to spliceosomal recognition of the acceptor.
        matrix[exon_offset - 3] = [-1.8, 0.95, -2.2, 0.65]
        matrix[exon_offset] = [0.1, -0.5, 1.0, -0.7]
        matrix[exon_offset + 1] = [0.0, 0.0, 0.0, 0.0]
        filters[index] = dict(filters[index], weight=matrix)
    return dict(filters=filters, V=model["V"], b=model["b"])


