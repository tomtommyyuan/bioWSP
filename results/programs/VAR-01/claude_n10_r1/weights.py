"""Hand-written splicing-strength model for MFASS-style exon/variant pairs.

f(x) = saturating (sigmoid-like) function of the best 5' splice site score
     + saturating function of the best 3' splice site score
     + exonic enhancer counts - exonic silencer counts.
Prediction = f(natural) - f(variant).  No weights are fitted; all come from
textbook splice-site nucleotide frequencies and known splicing-regulatory motifs.
"""
import numpy as np

L = 170
IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
NEG = -12.0  # forbidden letter at an invariant position


def lo(freqs):
    """log2 odds vs uniform, freqs in order A C G T."""
    f = np.asarray(freqs, float)
    f = f / f.sum()
    return np.log2(np.maximum(f, 1e-3) / 0.25)


# ---------------------------------------------------------------- 5' splice site
# positions -3 -2 -1 | +1 +2 +3 +4 +5 +6   (exon | intron)
def donor_pwm():
    rows = [
        lo([0.34, 0.36, 0.18, 0.12]),   # -3
        lo([0.62, 0.11, 0.12, 0.15]),   # -2
        lo([0.09, 0.03, 0.80, 0.08]),   # -1
        np.array([NEG, NEG, 2.0, NEG]),  # +1 G
        np.array([NEG, -3.0, NEG, 2.0]),  # +2 T (GC minor donor tolerated)
        lo([0.60, 0.03, 0.35, 0.02]),   # +3
        lo([0.70, 0.08, 0.12, 0.10]),   # +4
        lo([0.06, 0.05, 0.80, 0.09]),   # +5
        lo([0.16, 0.15, 0.19, 0.50]),   # +6
    ]
    return np.array(rows)


# ---------------------------------------------------------------- 3' splice site
# positions -20 .. -1 (intron, AG at -2,-1) then +1 +2 +3 (exon)
def acceptor_pwm():
    rows = []
    ppt = lo([0.10, 0.30, 0.12, 0.48])  # polypyrimidine tract
    for p in range(-20, -4):
        # the tract matters most close to the AG (-15..-5)
        s = PPT_FAR if p < -15 else PPT_NEAR
        rows.append(s * ppt)
    rows.append(lo([0.24, 0.32, 0.20, 0.24]) * 0.6)  # -4
    rows.append(lo([0.05, 0.70, 0.01, 0.24]))        # -3  (C/T)AG
    rows.append(np.array([2.0, NEG, NEG, NEG]))      # -2 A
    rows.append(np.array([NEG, NEG, 2.0, NEG]))      # -1 G
    rows.append(lo([0.26, 0.13, 0.49, 0.12]))        # +1
    rows.append(lo([0.25, 0.22, 0.20, 0.33]) * 0.5)  # +2
    rows.append(lo([0.27, 0.25, 0.25, 0.23]) * 0.3)  # +3
    return np.array(rows)


# windows (filter start positions) --------------------------------------------
# exon first base 41..81 -> AG at 39..80 -> acceptor filter start (AG at idx 18) 21..62
ACC_START, ACC_END = 19, 65
# exon last base 99..140 -> GT at 100..142 -> donor filter start (GT at idx 3) 97..139
DON_START, DON_END = 95, 142
# exonic region for regulatory motifs (always exonic: 81..99; usually ~55..125)
EX_START, EX_END = 52, 126
COMP_START, COMP_END = 64, 117
COMP_W = 0.12
DON_TH = (2.0, 5.0, 8.0, 11.0)
ACC_TH = (3.0, 6.0, 9.0, 12.0)
ACC_SCALE = 1.3
MOTIF_SCALE = 1.0
PPT_FAR, PPT_NEAR = 0.35, 0.6


def motif(seq, match=1.0, mismatch=-3.0):
    """Exact-ish match filter for an IUPAC string; fires 1 only on full match."""
    iu = {"A": "A", "C": "C", "G": "G", "T": "T", "R": "AG", "Y": "CT",
          "S": "CG", "W": "AT", "K": "GT", "M": "AC", "N": "ACGT"}
    w = np.full((len(seq), 4), mismatch)
    n = 0
    for i, ch in enumerate(seq):
        if ch == "N":
            w[i, :] = 0.0
            continue
        n += 1
        for b in iu[ch]:
            w[i, IDX[b]] = match
    return w, -(n - 1) * match


def build(features, classes):
    filters, V = [], []

    def add(weight, bias, pool, start, end, v):
        filters.append({"weight": np.asarray(weight, float), "bias": float(bias),
                        "pool": pool, "start": int(start), "end": int(end)})
        V.append(float(v))

    # Saturating ramp on site strength s:  sum_i c_i * relu(s - th_i)
    # slope 0.5 on [lo,mid1], 1 on [mid1,mid2], 0.5 on [mid2,hi], flat above.
    def ramp(pwm, start, end, ths, scale):
        t0, t1, t2, t3 = ths
        for th, c in ((t0, 0.5), (t1, 0.5), (t2, -0.5), (t3, -0.5)):
            add(pwm, -th, "max", start, end, c * scale)

    ramp(donor_pwm(), DON_START, DON_END, DON_TH, 1.0)
    ramp(acceptor_pwm(), ACC_START, ACC_END, ACC_TH, ACC_SCALE)

    # ---------------------------------------------------- exonic elements
    n_ex = EX_END - EX_START  # mean pooling divides by this; undo in V
    ese = [  # (motif, weight per occurrence)
        ("GAAGAA", 0.35), ("AAGAAG", 0.30), ("AGAAGA", 0.30),  # SRSF1 / Tra2b purine-rich
        ("GAAGAT", 0.2), ("GAAGAG", 0.2), ("GGAAGA", 0.2),
        ("GGAGGA", 0.2), ("GAGGAA", 0.2), ("AGAAGG", 0.2),
        ("AGAAAG", 0.15), ("GAAAGA", 0.15), ("AAAGAA", 0.15),
        ("GACGAC", 0.2), ("ACGACG", 0.15), ("TCGACG", 0.1),   # RESCUE-ESE GAC/CGA family
        ("CACGA", 0.15), ("GCGAA", 0.1),                       # SRSF1 SRSASGA-ish
        ("CAAGAA", 0.15), ("TGAAGA", 0.15), ("ATGAAG", 0.1),
    ]
    for m, v in ese:
        w, b = motif(m)
        add(w, b, "mean", EX_START, EX_END - len(m) + 1, MOTIF_SCALE * v * (n_ex - len(m) + 1))

    # degenerate purine-run enhancer: all-purine hexamer with >=2 A
    w = np.zeros((6, 4))
    w[:, 0] = 1.0; w[:, 2] = 0.75; w[:, 1] = -3.0; w[:, 3] = -3.0
    add(w, -5.0, "mean", EX_START, EX_END - 5, MOTIF_SCALE * 0.4 * (n_ex - 5))  # GAAGAA ~0.5/occurrence

    # base composition of the (probable) exon: A/G-rich exons are better enhanced,
    # T-rich ones are silenced.  Width-1 filter, kept positive by the bias -> linear.
    comp = np.array([[1.0, -0.3, 0.5, -1.0]])
    n_c = COMP_END - COMP_START
    add(comp + 0.0, 1.5, "mean", COMP_START, COMP_END, COMP_W * n_c)

    ess = [
        ("TAGGGA", 0.45), ("TAGGGT", 0.45), ("TTAGGG", 0.35),  # hnRNP A1
        ("TAGTTA", 0.2), ("TTAGTT", 0.2), ("CTTAGT", 0.15),
        ("GGGGG", 0.25), ("TGGGGG", 0.15),                      # hnRNP H/F G-runs
    ]
    # (decoy-donor and pyrimidine-run silencers left out on purpose: inside a fixed
    #  window they would also match the real 5'ss and the polypyrimidine tract)
    for m, v in ess:
        w, b = motif(m)
        add(w, b, "mean", EX_START, EX_END - len(m) + 1, -MOTIF_SCALE * v * (n_ex - len(m) + 1))

    K = len(filters)
    assert K <= 64, K
    return {"filters": filters, "V": np.array(V, float).reshape(1, K), "b": np.zeros(1)}
