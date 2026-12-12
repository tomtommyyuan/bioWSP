import numpy as np

# Column order A, C, G, T
IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC",
    "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "",
}
IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
COMP = {"A": "T", "C": "G", "G": "C", "T": "A", "R": "Y", "Y": "R", "S": "S",
        "W": "W", "K": "M", "M": "K", "B": "V", "V": "B", "D": "H", "H": "D", "N": "N"}

L = 300


def revcomp(s):
    return "".join(COMP[c] for c in reversed(s))


def motif(seq, mismatches=0, pool="max", start=0, end=None):
    """Filter giving relu(#matched informative positions - (n_inf - mismatches - 1)).
    = 1 for a match with `mismatches` mismatches, more for better matches."""
    w = len(seq)
    W = np.zeros((w, 4))
    n_inf = 0
    for j, c in enumerate(seq):
        allowed = IUPAC[c]
        if allowed:
            n_inf += 1
            for a in allowed:
                W[j, IDX[a]] = 1.0
    bias = -float(n_inf - mismatches - 1)
    # normalise so an exact match gives 1 (one at the mismatch limit gives 1/(mm+1))
    W = W / (mismatches + 1)
    bias = bias / (mismatches + 1)
    if end is None:
        end = L - w + 1
    return {"weight": W, "bias": bias, "pool": pool, "start": int(start), "end": int(end)}


def build(features, classes):
    filters = []
    coefs = []

    def add(f, c):
        filters.append(f)
        coefs.append(c)

    # 1. CpG dinucleotide density over the whole window (CpG islands: most non-TATA promoters).
    add(motif("CG", 0, "mean"), 45.0)
    # 2. CpG density in the core region around either possible TSS position (0..~120).
    add(motif("CG", 0, "mean", 0, 120), 15.0)
    # 3. G+C content over the whole window.
    gc = np.zeros((1, 4)); gc[0, 1] = gc[0, 2] = 1.0
    add({"weight": gc, "bias": 0.0, "pool": "mean", "start": 0, "end": L}, 9.0)
    # 3b. G+C content of the core promoter (indices 0..70 hold -49..+20 for plus-strand and
    #     -60..+10 for minus-strand promoters).
    add({"weight": gc, "bias": 0.0, "pool": "mean", "start": 0, "end": 70}, 3.0)
    # 4. Strongly GC-rich 24-bp stretches (fraction of window positions above ~75% GC).
    gc24 = np.zeros((24, 4)); gc24[:, 1] = gc24[:, 2] = 1.0
    add({"weight": gc24, "bias": -17.0, "pool": "mean", "start": 0, "end": L - 24 + 1}, 0.4)

    # 5. Clustered CpGs (CGCG): rare outside CpG islands even in GC-rich DNA.
    add(motif("CGCG", 0, "mean"), 60.0)
    # 6. G>C strand skew downstream of a plus-strand TSS (transcription-associated skew in
    #    the first exon / intron): fraction of 32-bp windows with G - C > 4.
    sk = np.zeros((32, 4)); sk[:, 2] = 0.25; sk[:, 1] = -0.25
    add({"weight": sk, "bias": -1.0, "pool": "mean", "start": 49, "end": L - 32 + 1}, 0.5)

    # Promoter transcription-factor motifs (both orientations), presence via max pool.
    tf = [
        ("GGGCGG", 0, 0.5),        # Sp1 GC box
        ("CCGCCC", 0, 0.5),
        ("GCGCATGCGC", 1, 0.7),    # NRF1
        ("CCGGAAGT", 1, 0.5),      # ETS (GABPA/ELK)
        ("ACTTCCGG", 1, 0.5),
        ("TGACGTCA", 1, 0.6),      # CREB/ATF (palindrome)
        ("AANATGGCG", 0, 0.5),     # YY1
        ("CGCCATNTT", 0, 0.5),
        ("RRCCAATSR", 0, 0.3),     # NF-Y CCAAT box
        ("SYATTGGYY", 0, 0.3),
        ("TCTCGCGAGA", 1, 0.6),    # ZNF143/ THAP11-like palindrome (common at CGI promoters)
        ("CACGTG", 0, 0.3),        # E-box (USF/MYC)
    ]
    for s, mm, c in tf:
        add(motif(s, mm, "max"), c)

    # Initiator around the TSS: plus strand TSS at index 49 (YYA+1NWYY with A at 49),
    # minus strand TSS at index 10 (reverse complement).
    # Exact-position pyrimidine(-1)/purine(+1) TSS dinucleotide: CA = 1, TA/CG = 0.5.
    yr = np.zeros((2, 4)); yr[0, 1] = 1.0; yr[0, 3] = 0.5; yr[1, 0] = 1.0; yr[1, 2] = 0.5
    add({"weight": yr, "bias": -1.0, "pool": "max", "start": 48, "end": 49}, 1.5)
    # minus strand: +1 at index 10 (complement T/C), -1 at index 11 (complement G/A): TG = 1
    ry = np.zeros((2, 4)); ry[0, 3] = 1.0; ry[0, 1] = 0.5; ry[1, 2] = 1.0; ry[1, 0] = 0.5
    add({"weight": ry, "bias": -1.0, "pool": "max", "start": 10, "end": 11}, 1.5)
    # Broader initiator context (YYANWYY / revcomp) around each TSS position.
    inr = "YYANWYY"  # A at offset 2
    add(motif(inr, 0, "max", 49 - 2, 49 - 2 + 1), 0.6)
    inr_rc = revcomp(inr)  # RRWNTRR, T at offset 4
    add(motif(inr_rc, 0, "max", 10 - 4, 10 - 4 + 1), 0.6)
    # DPE (RGWYV at +28..+32) for plus-strand promoters: +28 is index 49 + 27 = 76.
    add(motif("RGWYV", 0, "max", 76, 77), 0.3)

    # Negative evidence: Alu repeats (common in random genomic windows, GC/CpG-rich-ish).
    # 32-bp segments of the Alu consensus, both orientations, tolerating up to 9 mismatches
    # (old Alus are ~10-20% diverged); an exact copy scores 1.
    alu = [
        "GCCTGTAATCCCAGCACTTTGGGAGGCCGAGG",
        "GAGACCATCCCGGCTAAAACGGTGAAACCCCG",
        "TCTCTACTAAAAATACAAAAAATTAGCCGGGC",
        "GCCTGTAGTCCCAGCTACTCGGGAGGCTGAGG",
        "GCTTGCAGTGAGCCGAGATCGCGCCACTGCAC",
    ]
    for s in alu:
        assert len(s) == 32
        add(motif(s, 9, "max"), -1.5)
        add(motif(revcomp(s), 9, "max"), -1.5)
    # Poly-A / poly-T tracts (Alu tails, L1, AT-rich intergenic DNA).
    add(motif("AAAAAAAAAA", 1, "max"), -0.4)
    add(motif("TTTTTTTTTT", 1, "max"), -0.4)
    # (CA)n / (TG)n microsatellites.
    add(motif("CACACACACACACACA", 3, "max"), -1.0)
    add(motif("TGTGTGTGTGTGTGTG", 3, "max"), -1.0)

    K = len(filters)
    c = np.array(coefs, dtype=float)
    V = np.zeros((2, K))
    V[1] = c / 2.0
    V[0] = -c / 2.0
    # Offset: midpoint between typical promoter (CpG ~0.07, GC ~0.62) and background
    # (CpG ~0.01, GC ~0.41) contributions.
    offset = 45.0 * 0.025 + 15.0 * 0.025 + (9.0 + 3.0) * 0.47 + 0.7
    b = np.array([offset / 2.0, -offset / 2.0])
    return {"filters": filters, "V": V, "b": b}
