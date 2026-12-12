import numpy as np

# Hand-set promoter detector. Every number below is a hand-picked constant; nothing is fitted.
# Window: 300 bp, sense orientation, TSS near position 50 (so the window spans about -50..+250).

L = 300
IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "W": "AT", "S": "CG", "R": "AG", "Y": "CT", "K": "GT", "M": "AC", "N": "ACGT",
}
COMP = {"A": "T", "C": "G", "G": "C", "T": "A", "W": "W", "S": "S", "R": "Y", "Y": "R",
        "K": "M", "M": "K", "N": "N"}


def revcomp(s):
    return "".join(COMP[c] for c in reversed(s))


def motif(seq, match=1.0, mismatch=0.0):
    """One-hot match matrix: `match` for allowed bases, `mismatch` for the others."""
    w = np.full((len(seq), 4), mismatch, dtype=float)
    for j, ch in enumerate(seq):
        for b in IUPAC[ch]:
            w[j, IDX[b]] = match
    return w


def filt(weight, bias, pool, start=0, end=None):
    w = len(weight)
    if end is None:
        end = L - w + 1
    start = max(0, start)
    end = min(end, L - w + 1)
    return {"weight": np.asarray(weight, dtype=float), "bias": float(bias),
            "pool": pool, "start": int(start), "end": int(end)}


def build(features, classes):
    filters, coefs = [], []

    def add(f, c):
        filters.append(f)
        coefs.append(c)

    # 1. CpG dinucleotide density over the whole window (CpG islands: ~70% of human promoters).
    #    relu(x_C[t] + x_G[t+1] - 1) = 1 exactly at a CG.  Genome ~0.01, CGI promoters ~0.06-0.09.
    add(filt(motif("CG"), -1.0, "mean"), 45.0)
    # Extra weight on CpG density around the TSS core (-50..+150), where islands are densest.
    add(filt(motif("CG"), -1.0, "mean", 0, 200), 15.0)

    # 2. G+C content (promoters ~0.6, bulk genome ~0.41).
    add(filt(motif("S"), 0.0, "mean"), 4.0)

    # 3. TATA box TATAWAWR, about 30 bp upstream of the TSS (window positions ~14..30).
    #    +1 per matching base, -1 per mismatch; fires for >= 7/8 matches.
    add(filt(motif("TATAWAWR", 1.0, -1.0), -5.0, "max", 12, 32), 0.4)

    # 4. Initiator YYANWYY with the A at the TSS (~position 50, start of the 7-mer ~48).
    add(filt(motif("YYANWYY", 1.0, -1.0), -5.0, "max", 40, 58), 0.25)

    # 5. Sp1 GC box GGGCGG (either strand), typically upstream / around the TSS.
    for s in ("GGGGCGGGG", revcomp("GGGGCGGGG")):
        add(filt(motif(s, 1.0, -1.0), -6.0, "max", 0, 200), 0.15)

    # 6. Alu repeats: GC- and CpG-containing, common in random genomic windows, rare at TSSs.
    #    Conserved Alu 24-mers on both strands; fire when >= 18/24 bases match.
    alu = ["TGTAATCCCAGCACTTTGGGAGGC",   # left monomer
           "GGCGGGCGGATCACGAGGTCAGGA",   # left monomer (CpG-rich part)
           "TGTAGTCCCAGCTACTCGGGAGGC",   # right monomer
           "GAGGCGGAGCTTGCAGTGAGCCGA"]   # right monomer
    for s in alu:
        for t in (s, revcomp(s)):
            add(filt(motif(t), -17.0, "max"), -0.2)

    # 7. Long A or T homopolymer runs (Alu/L1 tails, intergenic background): mild negative.
    for s in ("AAAAAAAAAA", "TTTTTTTTTT"):
        add(filt(motif(s), -8.0, "max"), -0.3)

    K = len(filters)
    V = np.zeros((2, K))
    V[1] = np.array(coefs)
    # Bias: midpoint between a typical genomic window (CpG ~0.01, GC ~0.41 -> ~2.4)
    # and a typical CpG-island promoter (CpG ~0.07, GC ~0.62 -> ~6.7), shifted a bit low
    # because non-CGI promoters look more like background.
    b = np.array([0.0, -4.0])
    return {"filters": filters, "V": V, "b": b}
