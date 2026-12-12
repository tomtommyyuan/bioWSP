import numpy as np

# Column order A, C, G, T
_IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC",
    "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "",
}
_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
_COMP = {"A": "T", "C": "G", "G": "C", "T": "A", "R": "Y", "Y": "R", "S": "S", "W": "W",
         "K": "M", "M": "K", "B": "V", "V": "B", "D": "H", "H": "D", "N": "N"}


def _revcomp(s):
    return "".join(_COMP[c] for c in reversed(s))


def _motif(seq, mismatches=0, pool="max", start=0, end=None):
    """Filter scoring +1 per matching base at each specified position.

    Output = relu(matches - (L - 1 - mismatches)): exact match gives mismatches+1,
    each mismatch lowers it by 1, more than `mismatches` mismatches gives 0.
    """
    w = len(seq)
    W = np.zeros((w, 4))
    L = 0
    for j, ch in enumerate(seq):
        allowed = _IUPAC[ch]
        if not allowed:
            continue
        L += 1
        for b in allowed:
            W[j, _IDX[b]] = 1.0
    bias = -(L - 1 - mismatches)
    if end is None:
        end = 301 - w
    return {"weight": W, "bias": float(bias), "pool": pool, "start": int(start), "end": int(min(end, 301 - w))}


def build(features, classes):
    filters = []
    coefs = []

    def add(f, c):
        filters.append(f)
        coefs.append(c)

    # --- Composition: non-TATA promoters are overwhelmingly CpG islands ---
    # CpG dinucleotide frequency over the whole window (genome background ~1%, CGI ~7-10%)
    add(_motif("CG", pool="mean"), 30.0)
    # CpG frequency in the region that contains the TSS for both strands
    # (TSS at 49 for plus-strand, at 10 for minus-strand promoters); CpG density peaks at the TSS.
    add(_motif("CG", pool="mean", start=0, end=120), 15.0)
    # G+C content (background ~41%, promoters ~60-65%)
    add(_motif("S", pool="mean"), 4.0)

    # --- Promoter motifs (max-pooled presence near the TSS, both orientations) ---
    near = 170
    motif_list = [
        ("GGGGCGGGG", 1, 0.35),   # Sp1 GC box (1 mismatch allowed -> exact scores 2)
        ("GCGCATGCGC", 1, 0.35),  # NRF1 (palindromic)
        ("CCGGAAGT", 0, 0.6),     # ETS (GABPA/ELK)
        ("TGACGTCA", 1, 0.3),     # CRE (palindromic)
        ("RRCCAATSR", 0, 0.5),    # NF-Y CCAAT box
        ("AAGATGGCG", 0, 0.5),    # YY1
        ("TTCCCGCC", 0, 0.3),     # E2F-like
    ]
    seen = set()
    for seq, mm, c in motif_list:
        for s in (seq, _revcomp(seq)):
            if s in seen:
                continue
            seen.add(s)
            add(_motif(s, mismatches=mm, pool="max", start=0, end=near), c)

    # --- Features of non-promoter genomic background ---
    # Long A/T homopolymers (Alu/L1 poly-A tails, AT-rich intergenic DNA)
    add(_motif("AAAAAAAAAAAA", pool="max"), -0.4)
    add(_motif("TTTTTTTTTTTT", pool="max"), -0.4)

    K = len(filters)
    V = np.zeros((2, K))
    V[1, :] = np.array(coefs)
    # threshold: background ~2.2, CpG-island promoter ~6.5; non-CGI promoters in between
    b = np.array([0.0, -3.3])
    return {"filters": filters, "V": V, "b": b}
