"""Hand-set detector of TATA-less human promoters (EPD) in 300-bp forward-strand windows.

Every number below is a hand-chosen constant based on prior knowledge of promoter biology:
TATA-less promoters are mostly CpG-island promoters (high CpG, high GC), carry GC-rich
transcription-factor sites (Sp1, ETS/GABPA, NRF1, CREB, NF-Y, YY1, E-box) and are
depleted of Alu repeats and poly-A tracts, which are common in random genomic DNA.
"""
import numpy as np

L = 300
BASES = "ACGT"
IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC",
    "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "",
}
COMP = {"A": "T", "C": "G", "G": "C", "T": "A", "R": "Y", "Y": "R", "S": "S", "W": "W",
        "K": "M", "M": "K", "B": "V", "V": "B", "D": "H", "H": "D", "N": "N"}


def revcomp(s):
    return "".join(COMP[c] for c in reversed(s))


def motif_matrix(s):
    """+1 for every base allowed at a position (N = no constraint). Returns (w,4), #informative positions."""
    w = np.zeros((len(s), 4))
    informative = 0
    for j, ch in enumerate(s):
        allowed = IUPAC[ch]
        for b in allowed:
            w[j, BASES.index(b)] = 1.0
        if allowed:
            informative += 1
    return w, informative


def build(features, classes):
    filters = []
    coefs = []  # weight on (logit[promoter] - logit[no_promoter]) per pooled feature

    def add(weight, bias, pool, start, end, coef):
        weight = np.asarray(weight, dtype=float)
        w = weight.shape[0]
        end = min(end, L - w + 1)
        filters.append({"weight": weight, "bias": float(bias), "pool": pool,
                        "start": int(start), "end": int(end)})
        coefs.append(float(coef))
        return end - start

    def add_count(motif, per_site, start=0, end=L, mismatches=0, both=True):
        """Mean-pooled motif count over [start, end); coefficient scaled so each exact hit = per_site."""
        seqs = [motif]
        if both and revcomp(motif) != motif:
            seqs.append(revcomp(motif))
        for s in seqs:
            w, k = motif_matrix(s)
            # relu(matches - (k - mismatches - 1)): 1 at the allowed number of mismatches, mismatches+1 if exact
            n = min(end, L - len(s) + 1) - start
            add(w, -(k - mismatches - 1), "mean", start, end, per_site * n / (mismatches + 1))

    def add_present(motif, value, start=0, end=L, mismatches=0, both=True):
        """Max-pooled best match; an exact hit contributes `value`, partial hits proportionally less."""
        seqs = [motif]
        if both and revcomp(motif) != motif:
            seqs.append(revcomp(motif))
        for s in seqs:
            w, k = motif_matrix(s)
            add(w, -(k - mismatches - 1), "max", start, end, value / (mismatches + 1))

    # ---- 1. CpG dinucleotide density (the dominant signal: CpG islands) ----
    cg = np.zeros((2, 4)); cg[0, 1] = 1; cg[1, 2] = 1          # C then G
    n = add(cg, -1.0, "mean", 0, L, 0.0)
    coefs[-1] = 0.18 * n                                         # +0.18 per CpG in the window
    n = add(cg, -1.0, "mean", 0, 120, 0.0)                       # TSS-proximal part (TSS at 10 or 49)
    coefs[-1] = 0.08 * n                                         # extra +0.08 per CpG near the TSS

    # ---- 2. GC content ----
    gc = np.zeros((1, 4)); gc[0, 1] = 1; gc[0, 2] = 1
    n = add(gc, 0.0, "mean", 0, L, 0.0)
    coefs[-1] = 5.0                                              # +5 per unit GC fraction

    # fraction of 20-bp windows with >= 14 G/C (70%): indicator = relu(g-13) - relu(g-14)
    gc20 = np.zeros((20, 4)); gc20[:, 1] = 1; gc20[:, 2] = 1
    add(gc20, -13.0, "mean", 0, L, 1.5)
    add(gc20, -14.0, "mean", 0, L, -1.5)

    # ---- 3. Promoter transcription-factor motifs (both strands) ----
    add_count("GGGCGG", 0.30)                      # Sp1/KLF GC box
    add_count("CCGGAAG", 0.50)                     # ETS (GABPA, ELK1, ELF1)
    add_count("GCGCAYGCGC", 0.50, mismatches=1, both=False)  # NRF1 (palindrome)
    add_count("TGACGTCA", 0.50, mismatches=1, both=False)    # CREB/ATF (palindrome)
    add_count("TGACGY", 0.15)                      # CRE half site
    add_count("RRCCAATSR", 0.35)                   # NF-Y CCAAT box
    add_count("AANATGGCG", 0.35)                   # YY1
    add_count("CACGTG", 0.25, both=False)          # E-box (USF, MYC/MAX)
    add_count("CCCAGAATG", 0.25)                   # ZNF143 (SBS)

    # ---- 4. Positional initiator (Inr, YYANWYY) at the TSS ----
    # plus-strand promoters: TSS (A of Inr) at row 49; filter starts 2 bp before the A
    add_present("YYANWYY", 0.30, start=45, end=50, both=False)
    # minus-strand promoters: TSS at row 10, Inr reverse-complemented (RRWNTRR, T at offset 4)
    add_present(revcomp("YYANWYY"), 0.30, start=4, end=9, both=False)

    # ---- 5. Features of non-promoter genomic DNA ----
    # Alu repeats (most common GC-rich repeat in random windows); allow divergence of old copies
    add_present("TGTAATCCCAGCACTTTGG", -2.5, mismatches=4)
    add_present("CCTGTAGTCCCAGCTACT", -2.5, mismatches=4)
    add_present("CACTGCACTCCAGCCTGGG", -2.5, mismatches=4)
    # poly-A / poly-T tracts (Alu tails, AT-rich intergenic DNA)
    add_present("AAAAAAAAAA", -0.6, mismatches=1)

    coefs = np.array(coefs)
    K = len(filters)
    V = np.zeros((2, K))
    V[1] = coefs / 2.0
    V[0] = -coefs / 2.0
    bias = -4.3   # puts score 0 between GC-rich background (~0.5 GC, CpG-depleted) and weak CpG islands
    b = np.array([-bias / 2.0, bias / 2.0])
    return {"filters": filters, "V": V, "b": b}
