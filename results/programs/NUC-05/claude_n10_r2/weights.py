"""Hand-written detector of TATA-less human promoters (300-bp windows, forward strand).

Every number below is a hand-chosen constant (no training). The model is a sum of
interpretable evidence terms, all expressed in "points per occurrence":

  * CpG dinucleotide count (TATA-less promoters sit mostly in CpG islands; the bulk
    genome is strongly CpG-depleted: ~1 CpG / 100 bp vs ~8-10 / 100 bp in CGIs).
  * G+C content (promoters ~60-65 % GC, bulk genome ~41 %).
  * Extra weight for CpG and GC in the first 110 bp, which hold the TSS-proximal core
    (TSS at position 49 for plus-strand promoters, at position 10 for minus-strand ones).
  * Counts of classic TATA-less promoter motifs, both orientations: Sp1 GC-box, NRF1,
    ETS (GABPA/ELK), CRE (CREB/ATF), YY1, NF-Y CCAAT box, E-box CACGTG.
  * Initiator-like pyrimidine/purine at the annotated TSS.
  * Penalties for Alu elements (GC-rich, CpG-containing repeats that are the main
    GC-rich non-promoter sequence in the genome), poly-A / poly-T tracts and AT runs.
"""
import numpy as np

L = 300
IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC",
    "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT",
}
COL = {"A": 0, "C": 1, "G": 2, "T": 3}
COMP = {"A": "T", "C": "G", "G": "C", "T": "A", "R": "Y", "Y": "R", "S": "S", "W": "W",
        "K": "M", "M": "K", "B": "V", "V": "B", "D": "H", "H": "D", "N": "N"}

# Conserved, CpG-free stretches of the Alu consensus (AluY), forward orientation.
ALU_KMERS = [
    "TGTAATCCCAGCACTTTGG",
    "CCTGTAGTCCCAGCTACT",
    "GAGGCTGAGGCAGGAGAAT",
    "CACTGCACTCCAGCCTGGG",
]

# Score points (CpG-count units)
W_CPG = 1.0
W_CPG_CORE = 0.5
W_GC = 0.35
W_GC_CORE = 0.10
CORE_END = 110
W_ALU = -1.5
W_SKEW_GC = 0.2   # points per (G - C) downstream of position 49
W_SKEW_AT = 0.1   # points per (T - A) downstream of position 49
W_INR = 2.0
THRESHOLD = 62.0


def revcomp(m):
    return "".join(COMP[c] for c in reversed(m))


def motif_filter(m, mismatches=0):
    """Weight 1 for every allowed base, bias so that relu output is 1 for an exact
    match (mismatches=0) or (mismatches + 1 - number of mismatches found) otherwise."""
    w = np.zeros((len(m), 4))
    n_specific = 0
    for j, c in enumerate(m):
        if c == "N":
            continue
        n_specific += 1
        for b in IUPAC[c]:
            w[j, COL[b]] = 1.0
    bias = -(n_specific - 1 - mismatches)
    return w, float(bias)


def build(features, classes):
    filters = []
    coefs = []  # score contribution per unit of pooled output

    offset = [0.0]  # constant added to every window by "always-on" linear filters

    def add(w, bias, pool, start, end, coef_per_count, const=0.0):
        width = w.shape[0]
        end = min(end, L - width + 1)
        n = end - start
        filters.append({"weight": np.asarray(w, float), "bias": float(bias), "pool": pool,
                        "start": int(start), "end": int(end)})
        # mean pool -> convert "points per occurrence" to "points per mean unit"
        k = coef_per_count * (n if pool == "mean" else 1.0)
        coefs.append(k)
        offset[0] += k * const

    def add_motif(m, coef, start=0, end=L, both=True, pool="mean", mm=0):
        w, b = motif_filter(m, mm)
        add(w, b, pool, start, end, coef)
        if both and revcomp(m) != m:
            w, b = motif_filter(revcomp(m), mm)
            add(w, b, pool, start, end, coef)

    gc = np.zeros((1, 4)); gc[0, 1] = gc[0, 2] = 1.0

    # --- composition ---------------------------------------------------------
    add_motif("CG", W_CPG)                         # CpG count, whole window
    add_motif("CG", W_CPG_CORE, 0, CORE_END)       # CpG count, TSS-proximal part
    add(gc, 0.0, "mean", 0, L, W_GC)               # G+C count, whole window
    add(gc, 0.0, "mean", 0, CORE_END, W_GC_CORE)   # G+C count, TSS-proximal part

    # --- promoter motifs -------------------------------------------------------
    add_motif("GGGCGG", 1.0)                   # Sp1 / KLF GC-box
    add_motif("GCGCANGCGC", 3.0)               # NRF1 (palindromic)
    add_motif("CCGGAAG", 1.5)                  # ETS (GABPA, ELK1, ELF1)
    add_motif("TGACGTCA", 2.0)                 # full CRE (palindromic)
    add_motif("TGACGY", 0.5)                   # CRE half-site
    add_motif("AANATGGCG", 1.5)                # YY1
    add_motif("CCAAT", 0.5, 0, 200)            # NF-Y CCAAT box
    add_motif("CACGTG", 1.0)                   # E-box (USF/MYC/MAX)
    add_motif("GGGG", 0.3, 0, CORE_END)        # G-runs (G-quadruplex-prone promoter cores)

    # --- transcription-associated strand skew -----------------------------------
    # Sense strand is G/T-rich downstream of a TSS and C/A-rich upstream (divergent
    # transcription). Plus-strand windows: positions 49.. are downstream, read on the
    # sense strand. Minus-strand windows: positions 10.. are upstream, read on the
    # antisense strand. Both give forward-strand G>C and T>A from position 49 on.
    skew = np.array([[-W_SKEW_AT, -W_SKEW_GC, W_SKEW_GC, W_SKEW_AT]])
    add(skew, W_SKEW_GC, "mean", 49, L, 1.0, const=W_SKEW_GC)

    # --- initiator (BBCA+1BW) at the annotated TSS -------------------------------
    # rows: -2, -1, +1, +2, +3 relative to the TSS; columns A, C, G, T (log-odds-like)
    inr = np.array([[-0.3, 0.1, 0.1, 0.1],
                    [-0.8, 0.8, -0.6, 0.4],
                    [0.8, -0.8, 0.4, -0.6],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.2, -0.2, -0.2, 0.2]])
    add(inr, 3.0, "max", 47, 48, W_INR, const=3.0)              # plus strand: TSS at 49
    inr_rc = inr[::-1, ::-1]                                    # reverse complement
    add(inr_rc, 3.0, "max", 8, 9, W_INR, const=3.0)             # minus strand: TSS at 10

    # --- repeat / AT-rich penalties --------------------------------------------
    for k in ALU_KMERS:                        # up to 3 mismatches; exact hit = 4 units
        add_motif(k, W_ALU, pool="max", mm=3)
    add_motif("AAAAAAAA", -1.5, pool="max")
    add_motif("WWWWWWWWWWWW", -1.0, pool="max")

    K = len(filters)
    coefs = np.array(coefs)
    V = np.zeros((2, K))
    V[1] = coefs / 2.0
    V[0] = -coefs / 2.0
    t = THRESHOLD + offset[0]
    b = np.array([t / 2.0, -t / 2.0])
    return {"filters": filters, "V": V, "b": b}
