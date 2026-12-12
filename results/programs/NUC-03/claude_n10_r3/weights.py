"""Hand-written promoter detector (no training).

Every filter is a hand-made k-mer / composition detector; the final score is a hand-weighted
sum of the pooled filter outputs (approximate log-likelihood-ratio reasoning, see FINAL.md).
"""
import numpy as np

BASES = "ACGT"
IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC",
    "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "",
}
L = 300


def motif_weight(motif):
    """+1 for each allowed base at each specified position; N positions are all zero."""
    w = np.zeros((len(motif), 4))
    for j, ch in enumerate(motif):
        for b in IUPAC[ch]:
            w[j, BASES.index(b)] = 1.0
    return w


def n_specified(motif):
    return sum(1 for ch in motif if ch != "N")


def revcomp(motif):
    comp = {"A": "T", "C": "G", "G": "C", "T": "A", "R": "Y", "Y": "R", "S": "S", "W": "W",
            "K": "M", "M": "K", "B": "V", "V": "B", "D": "H", "H": "D", "N": "N"}
    return "".join(comp[c] for c in reversed(motif))


def kmer_filter(motif, mismatches=0, pool="mean", start=0, end=None):
    """Fires 1 for a perfect match (bias -(n-1)); with mismatches=1, perfect=2, one mismatch=1."""
    w = motif_weight(motif)
    n = n_specified(motif)
    bias = -(n - 1 - mismatches)
    if end is None:
        end = L - len(motif) + 1
    return {"weight": w, "bias": float(bias), "pool": pool, "start": int(start), "end": int(end)}


# (name, filter, coefficient on the promoter-vs-background score)
def feature_list():
    feats = []
    full = L  # number of positions approx for converting mean -> count
    per_pos = float(full)

    # --- composition -------------------------------------------------------------------
    # CpG dinucleotide density over the whole window: the strongest promoter signal (CpG islands).
    feats.append(("CpG", kmer_filter("CG"), 400.0))
    # G+C content over the whole window.
    gc = {"weight": motif_weight("S"), "bias": 0.0, "pool": "mean", "start": 0, "end": L}
    feats.append(("GC", gc, GC_W))
    # CpG density close to the TSS (TSS at ~50): CGIs are centered on the TSS.
    feats.append(("CpG_core", kmer_filter("CG", start=0, end=150), 150.0))
    # Clustered CpGs (two CpGs d bp apart): counts scale ~ density^2, so they reward dense,
    # unmethylated CpG islands much more than scattered CpGs in bulk DNA.
    if USE_PAIRS:
        for d in PAIR_SPACINGS:
            feats.append((f"CGpair{d}", kmer_filter("CG" + "N" * (d - 2) + "CG"), PAIR_W * per_pos))
    # Strand asymmetry downstream of TSS: G excess / C deficit on the transcribed (coding) strand.
    g_dn = {"weight": motif_weight("G"), "bias": 0.0, "pool": "mean", "start": 50, "end": L}
    c_dn = {"weight": motif_weight("C"), "bias": 0.0, "pool": "mean", "start": 50, "end": L}
    feats.append(("G_down", g_dn, SKEW_GC))
    feats.append(("C_down", c_dn, -SKEW_GC))
    if SKEW_AT:
        t_dn = {"weight": motif_weight("T"), "bias": 0.0, "pool": "mean", "start": 50, "end": L}
        a_dn = {"weight": motif_weight("A"), "bias": 0.0, "pool": "mean", "start": 50, "end": L}
        feats.append(("T_down", t_dn, SKEW_AT))
        feats.append(("A_down", a_dn, -SKEW_AT))

    # --- core promoter elements (positioned relative to TSS ~ index 50) ------------------
    # TATA box TATAWAWR at -31..-24 -> start index ~ 19; allow 10..34
    feats.append(("TATA", kmer_filter("TATAWAWR", pool="max", start=10, end=35), 2.0))
    # Initiator YYANWYY with A at +1 (index ~50): start index ~48; allow 42..56
    feats.append(("Inr", kmer_filter("YYANWYY", pool="max", start=42, end=57), 0.7))

    # --- TF sites enriched in promoters (counts) ---------------------------------------
    per_site = float(full)
    feats.append(("Sp1_f", kmer_filter("GGGCGG"), 1.0 * per_site))
    feats.append(("Sp1_r", kmer_filter("CCGCCC"), 1.0 * per_site))
    feats.append(("NRF1", kmer_filter("GCGCAYGCGC", mismatches=1), 1.0 * per_site))
    feats.append(("ETS_f", kmer_filter("CCGGAAGT"), 1.5 * per_site))
    feats.append(("ETS_r", kmer_filter("ACTTCCGG"), 1.5 * per_site))
    feats.append(("CRE", kmer_filter("TGACGTCA", mismatches=1), 0.7 * per_site))
    feats.append(("YY1_f", kmer_filter("AANATGGCG"), 1.5 * per_site))
    feats.append(("YY1_r", kmer_filter("CGCCATNTT"), 1.5 * per_site))
    feats.append(("NFY_f", kmer_filter("CCAAT", start=0, end=60), 0.5 * per_site / 5))
    feats.append(("NFY_r", kmer_filter("ATTGG", start=0, end=60), 0.5 * per_site / 5))

    # --- background (non-promoter) signals ----------------------------------------------
    # Alu elements (most abundant SINE; GC/CpG-rich, a common false positive)
    # 16-mer tiles of the Alu consensus on both strands; output = (#matching bases - 12), so a
    # tile fires for up to 3 mismatches (old, diverged Alus) and fires more for closer copies.
    if USE_ALU_TILES:
        for i, tile in enumerate(ALU_TILES):
            for strand, s in (("f", tile), ("r", revcomp(tile))):
                feats.append((f"Alu{i}{strand}", kmer_filter(s, mismatches=3, pool="max"), ALU_W))
    else:
        feats.append(("Alu1_f", kmer_filter("TGTAATCCCAGC", mismatches=1, pool="max"), -2.0))
        feats.append(("Alu1_r", kmer_filter("GCTGGGATTACA", mismatches=1, pool="max"), -2.0))
        feats.append(("Alu2_f", kmer_filter("GGCTCACGCC", mismatches=1, pool="max"), -2.0))
        feats.append(("Alu2_r", kmer_filter("GGCGTGAGCC", mismatches=1, pool="max"), -2.0))
    # long A/T homopolymers (Alu tails, L1, intergenic AT-rich DNA)
    feats.append(("polyA", kmer_filter("AAAAAAAAAA", pool="max"), -1.0))
    feats.append(("polyT", kmer_filter("TTTTTTTTTT", pool="max"), -1.0))
    # (CA)n / (TG)n microsatellites, the most common simple repeat in the human genome
    if USE_CA:
        feats.append(("CAn", kmer_filter("CACACACACACACA", mismatches=2, pool="max"), -1.0))
        feats.append(("TGn", kmer_filter("TGTGTGTGTGTGTG", mismatches=2, pool="max"), -1.0))
    motif_names = {"TATA", "Inr", "Sp1_f", "Sp1_r", "NRF1", "ETS_f", "ETS_r", "CRE", "YY1_f", "YY1_r",
                   "NFY_f", "NFY_r"}
    feats = [(n, f, c * MOTIF_SCALE if n in motif_names else c) for n, f, c in feats]
    return feats


USE_PAIRS = True
USE_ALU_TILES = True
ALU_W = -2.5
MOTIF_SCALE = 2.5
USE_CA = True
GC_W = 80.0
SKEW_GC = 30.0
SKEW_AT = 15.0
# substrings of the AluY consensus
ALU_TILES = ["CTCACGCCTGTAATCC", "TGTAATCCCAGCACTT", "CACTTTGGGAGGCCGA", "GAGGTCAGGAGATCGA",
             "GAGACCATCCCGGCTA", "TGTAGTCCCAGCTACT", "GGAGGCTGAGGCAGGA", "GTGAGCCGAGATCGCG",
             "CACTGCACTCCAGCCT"]
PAIR_SPACINGS = [2, 3, 4, 5, 6, 7, 8, 10, 12]
PAIR_W = -0.5
ONLY = None  # for probing: set of feature names to keep


def build(features, classes):
    feats = feature_list()
    if ONLY is not None:
        feats = [f for f in feats if f[0] in ONLY]
    filters = [f[1] for f in feats]
    coef = np.array([f[2] for f in feats], dtype=float)
    K = len(filters)
    V = np.zeros((2, K))
    pos = list(classes).index("promoter")
    V[pos] = coef
    b = np.zeros(2)
    b[pos] = OFFSET
    return {"filters": filters, "V": V, "b": b}


OFFSET = -46.0
