import numpy as np


def build(features, classes):
    """Hand-specified sequence evidence for a human transcription start site.

    No data, learned parameters, random draws, or external resources are used.
    Coordinates are zero based; the annotated start is approximately base 50.
    The composition score averages two fixed biological prototypes: regional
    CpG enrichment and a dinucleotide likelihood ratio. Shared motif and
    sequence-structure evidence is included once.
    """
    alphabet = "ACGT"
    filters = []
    coefficients = []

    def add(weight, bias, coefficient, pool="mean", start=0, end=None):
        weight = np.asarray(weight, dtype=np.float64)
        if end is None:
            end = 301 - len(weight)
        filters.append({"weight": weight, "bias": float(bias),
                        "pool": pool, "start": int(start), "end": int(end)})
        coefficients.append(float(coefficient))

    def composition(bases, coefficient, start, end):
        add([[float(base in bases) for base in alphabet]],
            0.0, coefficient, start=start, end=end)

    def exact(word, coefficient, start=0, end=None, pool="mean"):
        weight = [[float(base == letter) for base in alphabet]
                  for letter in word]
        # An exact occurrence activates by one, all other words by zero.
        add(weight, 1.0 - len(word), coefficient, pool, start, end)

    def motif(consensus, coefficient, start, end, slack=0.0):
        codes = {"A": "A", "C": "C", "G": "G", "T": "T",
                 "R": "AG", "Y": "CT", "W": "AT", "S": "CG",
                 "K": "GT", "M": "AC", "B": "CGT", "D": "AGT",
                 "H": "ACT", "V": "ACG", "N": "ACGT"}
        weight = [[float(base in codes[letter]) if letter != "N" else 0.0
                   for base in alphabet] for letter in consensus]
        informative = sum(letter != "N" for letter in consensus)
        # Exact matches score one; slack permits smaller partial matches.
        scale = 1.0 + slack
        add(np.asarray(weight) / scale,
            (scale - informative) / scale, coefficient,
            pool="max", start=start, end=end)

    # Most human promoters overlap unmethylated CpG-rich sequence. Give the
    # immediate start region slightly more influence than the distal exon.
    composition("CG", 0.20, 0, 50)
    composition("CG", 0.40, 50, 150)
    composition("CG", 0.20, 150, 300)
    exact("CG", 2.0, 0, 49)
    exact("CG", 4.5, 49, 149)
    exact("CG", 2.5, 149, 299)

    # A fixed first-order sequence model: a representative CpG-island
    # promoter is 60% GC, compared with 40% for genomic background. CpG
    # observed/expected ratios are assumed to be 0.7 and 0.2 respectively.
    # These are biological prototype values, not estimates from any data.
    promoter = np.array([0.20, 0.30, 0.30, 0.20])
    background = np.array([0.30, 0.20, 0.20, 0.30])
    for previous in alphabet:
        p_promoter = promoter.copy()
        p_background = background.copy()
        if previous == "C":
            for probabilities, retention in ((p_promoter, 0.7),
                                               (p_background, 0.2)):
                old_g = probabilities[2]
                new_g = old_g * retention
                probabilities *= (1.0 - new_g) / (1.0 - old_g)
                probabilities[2] = new_g
        for current, letter in enumerate(alphabet):
            # Six effective blocks of evidence temper the independence
            # assumption for a 300-base, compositionally correlated sequence.
            coefficient = 3.0 * np.log(p_promoter[current]
                                       / p_background[current])
            exact(previous + letter, coefficient)

    # GC enrichment over extended sequence is more persuasive than isolated
    # GC bases. The second hinge limits the influence of extreme GC content.
    gc32 = np.tile([0.0, 1.0 / 32, 1.0 / 32, 0.0], (32, 1))
    add(gc32, -0.50, 1.0)
    add(gc32, -0.75, -2.0)

    # Distinguish unmethylated CpG islands from GC-rich but CpG-depleted DNA.
    # GC is a composition control for CG; TA gives weak contrary evidence.
    exact("GC", -1.0)
    exact("TA", -0.5)

    # Several spacings between two exact CpGs give weak evidence for a
    # cluster without requiring a particular intervening sequence.
    for spacing in (3, 5, 7, 10, 15):
        weight = np.zeros((spacing + 2, 4), dtype=np.float64)
        weight[0, 1] = weight[1, 2] = 1.0
        weight[spacing, 1] = weight[spacing + 1, 2] = 1.0
        add(weight, -3.0, 0.6)

    # Modest transcription-associated G/C asymmetry downstream of the TSS.
    composition("G", 0.25, 50, 200)
    composition("C", -0.25, 50, 200)

    # TATA starts about 25--35 bases upstream of initiation. A fully matched
    # consensus earns more than a single-mismatch instance of the same box.
    motif("TATAWAWR", 0.70, 14, 28)
    motif("TATAWAWR", 0.25, 14, 28, slack=1.0)

    # Initiator consensus: its central A sits near the annotated TSS. Use a
    # small neighborhood to accommodate annotation and coordinate ambiguity.
    motif("YYANWYY", 0.25, 46, 52, slack=1.0)
    motif("YR", 0.10, 48, 52)

    # GC-box/SP1, ETS/GABP, NRF1, and NF-Y sites are common promoter signals.
    # Binding motifs may occur on either strand even though the input is
    # oriented in the direction of transcription.
    for word in ("GGGCGG", "CCGCCC"):
        motif(word, 0.18, 0, 100)
    for word in ("CCGGAAG", "CTTCCGG"):
        motif(word, 0.16, 0, 100, slack=1.0)
    motif("GCGCATGCGC", 0.18, 0, 100, slack=1.0)
    for word in ("CCAAT", "ATTGG"):
        motif(word, 0.08, 0, 30)

    # Additional core-promoter and proximal transcription-factor motifs.
    # Shorter TATA boxes cover legitimate sites with less conserved flanks.
    motif("TATAAA", 0.45, 14, 28)
    motif("TATATA", 0.20, 14, 28)
    motif("TATAAT", 0.20, 14, 28)
    # CREB and E-box sites are reverse-complement palindromes.
    motif("TGACGTCA", 0.22, 0, 100, slack=1.0)
    motif("CACGTG", 0.12, 0, 100)
    # YY1 and E2F sites, both orientations.
    for word in ("CGCCATNTT", "AANATGGCG"):
        motif(word, 0.14, 0, 100, slack=1.0)
    for word in ("TTTCGCGC", "GCGCGAAA"):
        motif(word, 0.14, 0, 100, slack=1.0)
    motif("TATCGATA", 0.10, 0, 100, slack=1.0)
    # Upstream TFIIB recognition element, just before the TATA neighborhood.
    motif("SSRCGCC", 0.10, 8, 22)

    # Simple repeats can have extreme base composition without being a
    # promoter. Keep this penalty small because real promoters also contain
    # short homopolymers and repeated GC boxes.
    for word in ("CCCCCCCC", "GGGGGGGG"):
        exact(word, -0.12, pool="max")

    v = np.zeros((len(classes), len(filters)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    positive = classes.index("promoter")
    negative = classes.index("no_promoter")
    v[positive] = coefficients
    v[negative] = 0.0
    # Equal weighting of the count prototype and Markov prototype includes
    # the average of their fixed offsets, (-1.60 + 0.0) / 2.
    b[positive] = -0.80
    return {"filters": filters, "V": v, "b": b}
