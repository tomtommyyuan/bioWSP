"""Hand-written enhancer detector (no training).

Score = composition evidence (GC content, CpG density, both over the whole window and its centre)
      + counts of transcription-factor motifs that are enriched in active enhancers
      - penalties for sequence that is GC/CpG-rich for reasons unrelated to regulation
        (Alu SINEs, (CA)n microsatellites) or typical of inert AT-rich DNA (long A/T runs).
All numbers below are written by hand from prior knowledge.
"""
import numpy as np

L = 400
BASES = "ACGT"
IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC",
    "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT",
}
COMP = {"A": "T", "C": "G", "G": "C", "T": "A", "R": "Y", "Y": "R", "S": "S", "W": "W",
        "K": "M", "M": "K", "B": "V", "V": "B", "D": "H", "H": "D", "N": "N"}

# human genome background base composition (~41% GC)
BG = {"A": 0.295, "C": 0.205, "G": 0.205, "T": 0.295}

# global knobs (hand-set)
CFG = dict(
    gc_full=10.0,       # per unit GC fraction, whole window (eval1-6: 6.0, eval7: 4.0, eval8: 8.0)
    gc_mid=10.0,        # per unit GC fraction, central 200 bp (eval1-6: 6.0, eval7: 4.0, eval8: 8.0)
    cpg_full=0.03,      # per CpG, whole window (eval1-6: 0.12, eval7: 0.20, eval8: 0.06)
    cpg_mid=0.03,       # per CpG, central 200 bp (eval1-6: 0.12, eval7: 0.20, eval8: 0.06)
    motif_scale=3.0,    # multiplies all motif per-occurrence weights   (v1: 1.0, eval3-9: 2.0)
    alu=-0.10,          # per unit of Alu-segment match above threshold (v1: -0.15 with 4 segments)
    l1=-0.15,           # per unit of L1-3'-end match above threshold
    use_alu=True,       # (v1: True)
    at_run=-0.05,       # per bp-position of >=12bp A/T run (v1: -0.05)
    ca_rep=-0.4,        # per unit of (CA)n match (v1: -0.4)
    polya=0.0,          # poly-A / poly-T >= 12 bp present (eval5: -0.5)
)


def rc(s):
    return "".join(COMP[c] for c in reversed(s))


def pwm_from_iupac(s):
    """+1 for every allowed base, 0 otherwise; returns (weight, n_specific)."""
    w = np.zeros((len(s), 4))
    n = 0
    for j, c in enumerate(s):
        if c == "N":
            continue
        n += 1
        for b in IUPAC[c]:
            w[j, BASES.index(b)] = 1.0
    return w, n


def p_match(s):
    p = 1.0
    for c in s:
        p *= sum(BG[b] for b in IUPAC[c])
    return p


def motif_filter(s, pool="mean", start=0, end=None, slack=0):
    """Exact-match counter: output 1 (+slack) at an exact match, 0 with >slack mismatches."""
    w, n = pwm_from_iupac(s)
    if end is None:
        end = L - len(s) + 1
    return {"weight": w, "bias": float(-(n - 1 - slack)), "pool": pool, "start": start, "end": end}


# (consensus, per-occurrence log-odds weight, add reverse complement?)
MOTIFS = [
    ("TGASTCA", 0.45, False),          # AP-1 (FOS/JUN) - the most widespread enhancer motif
    ("TGACGTCA", 0.35, False),         # CRE (ATF/CREB)
    ("SCGGAAGY", 0.35, True),          # ETS (GABPA/ELK/ETS1)
    ("GGGGCGGGG", 0.30, True),         # SP/KLF GC box
    ("GCCMCACCC", 0.25, True),         # KLF CACCC box
    ("CCASYAGRKGGCRS", 0.40, True),    # CTCF core
    ("GCGCAYGCGC", 0.30, False),       # NRF1
    ("RRCCAATSR", 0.25, True),         # NF-Y CCAAT box
    ("CACGTG", 0.25, False),           # E-box (USF/MYC/MAX)
    ("TTRCGYAA", 0.30, False),         # C/EBP
    ("ACATTCCW", 0.20, True),          # TEAD
    ("TGTGGTTW", 0.20, True),          # RUNX
    ("GTTAATNATTAAC", 0.40, False),    # HNF1
    ("CAAAGKYCA", 0.20, True),         # HNF4 / NR DR1
    ("GGGRNTTTCC", 0.30, True),        # NF-kB
    ("AAGATGGCGGC", 0.35, True),       # YY1
    ("CTAWWWWTAG", 0.20, False),       # MEF2
    ("AACCGGTT", 0.30, False),         # GRHL
    ("GCGTGGGCG", 0.25, True),         # EGR1
    ("GAAASYGAAA", 0.20, True),        # IRF
]

# AluY consensus fragments (forward); old Alus have lost many CpGs (CG->TG/CA), allowed below.
ALU_SEGS = [
    "GGCCGGGCGCGGTGGCTCACGCCTGTAATCCC",
    "GAGGCCGAGGCGGGCGGATCACGAGGTCAGGA",
    "CGGCTAAAACGGTGAAACCCCGTCTCTACTAA",
    "TGTAGTCCCAGCTACTCGGGAGGCTGAGGCAG",
    "GAGAATGGCGTGAACCCGGGAGGCGGAGCTTG",
    "GAGCCGAGATCGCGCCACTGCACTCCAGCCTG",
]
# 3' end of L1 (L1HS/L1PA 3' UTR, just upstream of the poly-A tail); most L1 copies are 5'-truncated
# so this end is the part most often present.
L1_SEGS = [
    "TGCACATGTACCCTAAAACTTAAAGTATAATA",
]


def alu_pwm(seg):
    w = np.zeros((len(seg), 4))
    for j, c in enumerate(seg):
        w[j, BASES.index(c)] = 1.0
        if c == "C" and j + 1 < len(seg) and seg[j + 1] == "G":
            w[j, BASES.index("T")] = 1.0
        if c == "G" and j > 0 and seg[j - 1] == "C":
            w[j, BASES.index("A")] = 1.0
    return w


def rc_pwm(w):
    return w[::-1, ::-1].copy()


def build(features, classes):
    filters, wts = [], []
    exp_bg, exp_enh = [], []   # expected feature values under background / enhancer-like composition

    def add(f, w, e_bg, e_enh):
        filters.append(f)
        wts.append(w)
        exp_bg.append(e_bg)
        exp_enh.append(e_enh)

    # reference compositions used only to place the intercept (dev runs showed enhancer windows
    # are only modestly GC-richer than background, so the decision point sits near GC ~0.43)
    gc_bg, gc_enh = 0.37, 0.45
    cpg_bg, cpg_enh = 0.008, 0.018  # CpG per bp

    # --- composition ---
    gcw = np.array([[0.0, 1.0, 1.0, 0.0]])
    add({"weight": gcw, "bias": 0.0, "pool": "mean", "start": 0, "end": L}, CFG["gc_full"], gc_bg, gc_enh)
    add({"weight": gcw.copy(), "bias": 0.0, "pool": "mean", "start": 100, "end": 300}, CFG["gc_mid"], gc_bg, gc_enh)
    cg = np.zeros((2, 4)); cg[0, 1] = 1.0; cg[1, 2] = 1.0
    n_full = L - 1
    add({"weight": cg, "bias": -1.0, "pool": "mean", "start": 0, "end": n_full},
        CFG["cpg_full"] * n_full, cpg_bg, cpg_enh)
    add({"weight": cg.copy(), "bias": -1.0, "pool": "mean", "start": 100, "end": 299},
        CFG["cpg_mid"] * 199, cpg_bg, cpg_enh)

    # long A/T-only runs (>=12 bp): typical of inert / L1-rich DNA
    at = np.zeros((12, 4)); at[:, 0] = 1.0; at[:, 3] = 1.0
    n_at = L - 12 + 1
    add({"weight": at, "bias": -11.0, "pool": "mean", "start": 0, "end": n_at}, CFG["at_run"] * n_at, 0.03, 0.01)

    # (CA)n / (TG)n microsatellites: GC-neutral, non-regulatory
    for unit in ("CA", "TG"):
        s = unit * 8
        f = motif_filter(s, pool="max", slack=2)
        add(f, CFG["ca_rep"], 0.0, 0.0)

    # --- TF motifs (both strands) ---
    for cons, w, both in MOTIFS:
        seqs = [cons, rc(cons)] if both and rc(cons) != cons else [cons]
        for s in seqs:
            f = motif_filter(s)
            npos = f["end"] - f["start"]
            pm = p_match(s) * npos
            add(f, CFG["motif_scale"] * w * npos, pm / npos, 2.0 * pm / npos)

    # homopolymer A / T tracts (>=12 bp): SINE / L1 poly-A tails
    for b in (0, 3):
        h = np.zeros((12, 4)); h[:, b] = 1.0
        add({"weight": h, "bias": -11.0, "pool": "max", "start": 0, "end": n_at}, CFG["polya"], 0.0, 0.0)

    # --- transposable-element penalty (Alu, L1 3' end) ---
    if CFG["use_alu"]:
        for seg, wt in [(s, CFG["alu"]) for s in ALU_SEGS] + [(s, CFG["l1"]) for s in L1_SEGS]:
            assert len(seg) == 32, seg
            w = alu_pwm(seg)
            for ww in (w, rc_pwm(w)):
                add({"weight": ww, "bias": -21.0, "pool": "max", "start": 0, "end": L - 32 + 1},
                    wt, 0.0, 0.0)

    K = len(filters)
    assert K <= 64, K
    wts = np.array(wts)
    # intercept: midpoint between expected scores of background-like and enhancer-like windows
    mid = 0.5 * (np.dot(wts, exp_bg) + np.dot(wts, exp_enh))
    V = np.zeros((2, K))
    V[1] = wts
    b = np.array([0.0, -mid])
    return {"filters": filters, "V": V, "b": b}
