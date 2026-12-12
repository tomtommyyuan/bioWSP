"""Hand-set CNN for TATA-less promoter detection (no training).

Core idea: most TATA-less human promoters are CpG-island promoters, so the window
is GC-rich and, above all, not depleted of CpG dinucleotides (genomic background
has ~1 CpG per 100 bp, CpG islands ~6-10).  On top of CpG/GC density the model
adds a few TATA-less promoter motifs (SP1 GC-box, NRF1, ETS/GABPA, NF-Y CCAAT box,
CREB, YY1, Inr at the expected TSS positions) and subtracts evidence for Alu
repeats, the main source of GC/CpG-rich non-promoter windows, and poly-A/T runs.
"""
import numpy as np

BASES = "ACGT"
IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC",
    "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT",
}
L = 300


def pwm(consensus, mismatches, unit=None):
    """+1 for allowed bases, -1 otherwise (0 for N positions), scaled so that a
    hit with `unit` mismatches gives relu output 1 (default: exact match), and
    `mismatches` mismatches give a small positive value; more give 0."""
    if unit is not None:
        w, b = pwm(consensus, mismatches)
        f = 1.0 / (1.0 - 2.0 * unit / (2 * mismatches + 1))
        return w * f, b * f
    w = np.zeros((len(consensus), 4))
    informative = 0
    for i, ch in enumerate(consensus):
        allowed = IUPAC[ch]
        if ch == "N":
            continue
        informative += 1
        for c, b in enumerate(BASES):
            w[i, c] = 1.0 if b in allowed else -1.0
    scale = 1.0 / (2 * mismatches + 1)
    bias = -(informative - 2 * mismatches) + 1
    return w * scale, bias * scale


def revcomp(w):
    # columns A,C,G,T reversed = T,G,C,A = complement
    return w[::-1, ::-1].copy()


def build(features, classes):
    filters = []
    coefs = []  # contribution to score (logit promoter - logit no_promoter)

    def add(w, bias, pool, start, end, coef):
        filters.append({"weight": np.asarray(w, float), "bias": float(bias),
                        "pool": pool, "start": int(start), "end": int(end)})
        coefs.append(float(coef))

    # ---- composition features (mean pool -> per-position frequency) ----------
    cg = np.zeros((2, 4)); cg[0, 1] = 1; cg[1, 2] = 1        # C then G
    n_cg = L - 1
    # CpG count over whole window: 1.0 per CpG
    add(cg, -1.0, "mean", 0, n_cg, 1.0 * n_cg)
    # extra weight for CpGs near the TSS (TSS at 10 or 49 -> left part)
    add(cg, -1.0, "mean", 0, 150, 0.5 * 150)
    # G+C content: 0.08 per G/C base
    gc = np.array([[0, 1, 1, 0]], float)
    add(gc, 0.0, "mean", 0, L, 0.08 * L)
    # GpC (reverse dinucleotide) as a control: GC-rich isochores have GpC but few
    # CpG; CpG islands have both. Small negative weight sharpens CpG o/e.
    gpc = np.zeros((2, 4)); gpc[0, 2] = 1; gpc[1, 1] = 1
    add(gpc, -1.0, "mean", 0, n_cg, -0.15 * n_cg)

    # ---- promoter motifs (max pool over the window, both strands) -------------
    motifs = [
        # consensus,     mismatches, weight, palindromic
        ("GGGGCGGGGC", 1, 1.5, False),   # SP1/KLF GC box
        ("GCGCATGCGC", 1, 2.0, True),    # NRF1
        ("CCGGAAGTG", 1, 1.5, False),    # ETS / GABPA
        ("RRCCAATSRG", 1, 1.0, False),   # NF-Y CCAAT box
        ("TGACGTCA", 0, 1.5, True),      # CREB/ATF CRE
        ("AAGATGGCGGC", 1, 1.0, False),  # YY1
    ]
    for cons, mm, wt, pal in motifs:
        w, b = pwm(cons, mm)
        add(w, b, "max", 0, L - len(cons) + 1, wt)
        if not pal:
            add(revcomp(w), b, "max", 0, L - len(cons) + 1, wt)

    # Initiator YYANWYY with A(+1) at the TSS.
    # plus-strand promoter: TSS at position 49 -> filter start ~47
    w, b = pwm("YYANWYY", 0)
    add(w, b, "max", 43, 52, 0.7)
    # minus-strand promoter: TSS at position 10, motif reverse-complemented,
    # complement of the A sits at offset 4 of the 7-mer -> start ~6
    add(revcomp(w), b, "max", 2, 11, 0.7)

    # ---- negative evidence: Alu repeats and poly-A/T ----------------------------
    # Alu consensus segments (both monomers); CpG sites written as YR because
    # in real Alus they decay to TpG / CpA.  Up to ~25% mismatches tolerated,
    # output 1 at ~13% divergence (typical AluS/AluJ).
    alu_segments = [
        "CTCAYRCCTGTAATCCCAGCACTTTGGGAGG",   # left monomer
        "GGATCAYRAGGTCAGGAGATYRAGACCATCC",   # left monomer, 3' part
        "CCTGTAGTCCCAGCTACTYRGGAGGCTGAGG",   # right monomer
        "GCACTCCAGCCTGGGYRACAGAGYRAGACTC",   # right monomer, 3' part
    ]
    for seg in alu_segments:
        w, b = pwm(seg, 8, unit=4)
        add(w, b, "max", 0, L - len(seg) + 1, -3.0)
        add(revcomp(w), b, "max", 0, L - len(seg) + 1, -3.0)

    w, b = pwm("AAAAAAAAAAAA", 1)
    add(w, b, "max", 0, L - 12 + 1, -1.0)
    add(revcomp(w), b, "max", 0, L - 12 + 1, -1.0)

    # ---- output layer --------------------------------------------------------
    K = len(filters)
    V = np.zeros((2, K))
    V[1, :] = np.array(coefs) / 2.0
    V[0, :] = -np.array(coefs) / 2.0
    # Expected background (non-promoter) score ~ 3 CpG + 0.75 + 0.08*120
    # - 0.15*13 GpC ~ 11; CpG-island promoter ~ 20+5+15-4 + motifs ~ 38;
    # non-CGI promoter ~ 16-19; Alu-containing windows pushed far down.
    # Threshold between background/GC-rich isochores and non-CGI promoters.
    offset = -17.0
    b = np.array([-offset / 2.0, offset / 2.0])
    return {"filters": filters, "V": V, "b": b}
