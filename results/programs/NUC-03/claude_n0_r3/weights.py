"""Hand-written promoter detector (no training).

Every number below is a constant chosen from prior knowledge of human promoter biology:
  * CpG-island composition (CpG dinucleotide density, GC content, GC-rich stretches),
  * position-anchored core-promoter motifs (TATA box ~30 bp upstream of the TSS, Initiator at the TSS),
  * common promoter-proximal TF sites (Sp1 GC box, NRF1, ETS, CREB),
  * depletion of long poly-A / poly-T tracts (typical of repeats / AT-rich intergenic DNA).
Window layout (from TASK.md): oriented 5'->3' in the direction of transcription, TSS near position 50.
"""
import numpy as np

L = 300
TSS = 50
ALPHA = "ACGT"
IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "W": "AT", "S": "CG", "R": "AG", "Y": "CT", "K": "GT", "M": "AC",
    "N": "",  # N: no constraint, weight 0 everywhere
}


def motif(seq, match=1.0, mismatch=0.0):
    """IUPAC consensus -> (w, 4) weight matrix: `match` on allowed bases, `mismatch` otherwise."""
    W = np.zeros((len(seq), 4))
    for j, ch in enumerate(seq):
        allowed = IUPAC[ch]
        if not allowed:
            continue
        for c, base in enumerate(ALPHA):
            W[j, c] = match if base in allowed else mismatch
    return W


def n_specified(seq):
    return sum(1 for ch in seq if IUPAC[ch])


def build(features, classes):
    filters = []
    coefs = []  # contribution of each pooled feature to score = logit[promoter] - logit[no_promoter]

    def add(weight, bias, pool, start, end, coef):
        w = weight.shape[0]
        end = min(end, L - w + 1)
        start = max(0, start)
        filters.append({"weight": np.asarray(weight, dtype=float), "bias": float(bias),
                        "pool": pool, "start": int(start), "end": int(end)})
        coefs.append(float(coef))

    # ---------------- composition (CpG island signal) ----------------
    # CpG dinucleotide indicator: relu(C[t] + G[t+1] - 1) = 1 exactly at "CG".
    cg = np.zeros((2, 4)); cg[0, 1] = 1.0; cg[1, 2] = 1.0
    # mean over the whole window = CpG density. coef 150 -> +0.5 per CpG in the window.
    add(cg, -1.0, "mean", 0, L, 150.0)
    # extra weight for CpGs in the TSS-centred core (-30..+100), where CpG islands are densest.
    add(cg, -1.0, "mean", TSS - 30, TSS + 100, 0.25 * 130)

    # GC fraction of the window: +1 per 0.1 GC.
    gc1 = np.array([[0.0, 1.0, 1.0, 0.0]])
    add(gc1, 0.0, "mean", 0, L, 10.0)

    # GC-rich stretches: 20-bp windows with >= 15 G/C (relu(GCcount - 14)), averaged.
    gc20 = np.tile(gc1, (20, 1))
    add(gc20, -14.0, "mean", 0, L, 0.3)

    # ---------------- core promoter elements (position-anchored) ----------------
    # TATA box TATAWAWR, centred ~ -30 (start ~ position 19); allow slack for TSS jitter.
    tata = "TATAWAWR"
    add(motif(tata), -(n_specified(tata) - 1.5), "max", TSS - 38, TSS - 18, 1.0)
    # Initiator YYANWYY with the A at the TSS (+1): motif start ~ TSS-2.
    inr = "YYANWYY"
    add(motif(inr), -(n_specified(inr) - 1.0), "max", TSS - 8, TSS + 4, 0.5)
    # Downstream promoter element-ish / TCT? Too weak; omitted.

    # ---------------- proximal TF sites (anywhere in window) ----------------
    for site, coef in [
        ("GGGGCGGGG", 0.5),   # Sp1 GC box
        ("CCCCGCCCC", 0.5),   # Sp1 GC box, reverse complement
        ("GCGCATGCGC", 0.6),  # NRF1
        ("CCGGAAGT", 0.4),    # ETS (GABPA/ELK)
        ("ACTTCCGG", 0.4),    # ETS reverse complement
        ("TGACGTCA", 0.4),    # CREB/ATF (CRE)
    ]:
        add(motif(site), -(n_specified(site) - 1.5), "max", 0, L, coef)

    # ---------------- negative evidence ----------------
    # long poly-A / poly-T tracts (Alu tails, AT-rich intergenic DNA): >= 11 of 12.
    add(motif("A" * 12), -10.5, "max", 0, L, -0.5)
    add(motif("T" * 12), -10.5, "max", 0, L, -0.5)

    K = len(filters)
    c = np.array(coefs)
    V = np.zeros((2, K))
    V[0] = -0.5 * c
    V[1] = 0.5 * c
    # Offset: centres the score between typical genomic background (GC ~0.41, ~3 CpGs per 300 bp)
    # and typical promoter windows (GC ~0.6, >= 15 CpGs); see FINAL.md.
    B = -8.0
    b = np.array([-0.5 * B, 0.5 * B])
    return {"filters": filters, "V": V, "b": b}
