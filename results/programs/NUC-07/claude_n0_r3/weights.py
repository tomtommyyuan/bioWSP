import numpy as np

# Column order: A, C, G, T
A, C, G, T = 0, 1, 2, 3
L = 1000


def _motif(seq, mismatch_penalty=-1.0):
    """Exact-match detector: +1 for the consensus base, penalty otherwise; bias so a perfect match gives 1."""
    w = np.full((len(seq), 4), mismatch_penalty)
    for j, ch in enumerate(seq):
        w[j, "ACGT".index(ch)] = 1.0
    return w, -(len(seq) - 1.0)


def build(features, classes):
    """H3K4me3 in K562 marks active promoters, which in human are overwhelmingly CpG islands.
    Score = linear combination of CpG density, GC content, GC-rich stretches and promoter motifs."""
    filters = []
    weights_pos = []

    def add(weight, bias, pool, start, end, v):
        filters.append({"weight": np.asarray(weight, float), "bias": float(bias),
                        "pool": pool, "start": int(start), "end": int(end)})
        weights_pos.append(float(v))

    # 1. CpG dinucleotide density over the whole window (main signal: CpG islands).
    cg = np.zeros((2, 4)); cg[0, C] = 1; cg[1, G] = 1
    add(cg, -1.0, "mean", 0, L - 1, 40.0)
    # 2. CpG density in the central 400 bp (peaks tend to sit near the window centre).
    add(cg, -1.0, "mean", 300, 700, 15.0)
    # 3. Overall G+C content.
    gc = np.zeros((1, 4)); gc[0, C] = 1; gc[0, G] = 1
    add(gc, 0.0, "mean", 0, L, 5.0)
    # 4. GC-rich stretches: relu(#GC in 20 bp - 13), averaged (CpG-island-like runs).
    gcr = np.zeros((20, 4)); gcr[:, C] = 1; gcr[:, G] = 1
    add(gcr, -13.0, "mean", 0, L - 19, 0.5)
    # 5. Counts of core-promoter transcription-factor motifs (both strands where not palindromic).
    for m in ["GGGCGG", "CCGCCC",          # Sp1 GC-box (both strands)
              "CGCATGCG",                   # NRF1 core
              "CCGGAAG", "CTTCCGG",        # ETS (GABPA / ELK) sites, abundant at CpG promoters
              "TGACGTCA",                   # CREB/ATF CRE (palindrome)
              "CCAAT", "ATTGG",            # NF-Y CCAAT box
              ]:
        w, bvalue = _motif(m)
        add(w, bvalue, "mean", 0, L - len(m) + 1, 60.0 if len(m) >= 6 else 15.0)
    # 6. Negative evidence: long A/T homopolymers (A-rich tails of repeats, AT-rich intergenic/heterochromatin).
    for base in (A, T):
        w = np.full((12, 4), -1.0); w[:, base] = 1.0
        add(w, -10.0, "mean", 0, L - 11, -30.0)
    # 7. Negative evidence: TpA-rich / AT-rich stretches (lack of GC over 20 bp).
    at = np.zeros((20, 4)); at[:, A] = 1; at[:, T] = 1
    add(at, -15.0, "mean", 0, L - 19, -0.5)

    K = len(filters)
    V = np.zeros((2, K))
    V[1] = np.array(weights_pos)
    # Threshold at a midpoint between typical negative (CpG ~0.01, GC ~0.40) and positive
    # (CpG ~0.045, GC ~0.56) windows.
    b = np.array([0.0, -3.8])
    if list(classes) != ["no_H3K4me3", "H3K4me3"]:
        idx = {c: i for i, c in enumerate(classes)}
        V2 = np.zeros_like(V); b2 = np.zeros_like(b)
        V2[idx["H3K4me3"]] = V[1]; b2[idx["H3K4me3"]] = b[1]
        V, b = V2, b2
    return {"filters": filters, "V": V, "b": b}
