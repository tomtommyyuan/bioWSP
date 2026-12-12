import numpy as np

L = 170
IDX = {"A": 0, "C": 1, "G": 2, "T": 3}


def _logodds(rows, floor=-8.0):
    """rows: list of (pA, pC, pG, pT) -> log2(p / 0.25), clipped below at `floor`."""
    p = np.asarray(rows, dtype=float)
    with np.errstate(divide="ignore"):
        w = np.log2(p / 0.25)
    return np.maximum(w, floor)


# ---------------------------------------------------------------- 5' splice site
# positions exon -3..-1, intron +1..+6 (consensus MAG|GTRAGT); human 5'ss frequencies
DONOR = _logodds([
    (0.33, 0.36, 0.19, 0.12),   # -3
    (0.60, 0.13, 0.13, 0.14),   # -2
    (0.09, 0.04, 0.80, 0.07),   # -1
    (0.25, 0.25, 0.25, 0.25),   # +1 G   (set below)
    (0.25, 0.25, 0.25, 0.25),   # +2 T   (set below)
    (0.60, 0.02, 0.36, 0.02),   # +3
    (0.70, 0.08, 0.12, 0.10),   # +4
    (0.06, 0.06, 0.80, 0.08),   # +5
    (0.15, 0.15, 0.17, 0.53),   # +6
])
# a broken GT kills the site outright (below every threshold); GC is a weak but real donor
DONOR[3] = [-30.0, -30.0, 2.0, -30.0]
DONOR[4] = [-30.0, -4.0, -30.0, 2.0]

# ---------------------------------------------------------------- 3' splice site
# positions intron -20..-1, exon +1..+3 (Y-rich tract, YAG|G)
PPT_SCALE = 1.0
_acc = []
for pos in range(-20, 0):
    if pos <= -16:
        _acc.append((0.15, 0.30, 0.15, 0.40))
    elif pos <= -5:
        _acc.append((0.08, 0.35, 0.07, 0.50))
    elif pos == -4:
        _acc.append((0.25, 0.30, 0.17, 0.28))
    elif pos == -3:
        _acc.append((0.06, 0.70, 0.004, 0.236))
    else:
        _acc.append((0.25, 0.25, 0.25, 0.25))
_acc += [(0.25, 0.13, 0.50, 0.12), (0.25, 0.20, 0.20, 0.35), (0.25, 0.25, 0.25, 0.25)]
ACCEPTOR = _logodds(_acc)
ACCEPTOR[:16] *= PPT_SCALE                    # tract positions -20..-5
ACCEPTOR[18] = [2.0, -30.0, -30.0, -30.0]   # A of AG
ACCEPTOR[19] = [-30.0, -30.0, 2.0, -30.0]   # G of AG

# exonic regulatory composition, mean-centred: purine (GA-rich ESE) helps, T / C (ESS-like) hurts
COMP = np.array([0.25, -0.15, 0.20, -0.30])


def _filt(weight, bias, pool, start, end):
    return {"weight": np.asarray(weight, dtype=float), "bias": float(bias), "pool": pool,
            "start": int(start), "end": int(end)}


CFG = dict(site_pool="max", anchored=False, central=0.8, decoy=0.0, motif_scale=1.0,
           donor_pieces=((1.0, 1.0), (10.0, -0.7)), acc_pieces=((2.0, 1.0), (13.0, -0.7)),
           motifs=[  # ESEs: GAA / GGA (SR-protein, GAAGAA, GGAGGA); ESSs: TAG (hnRNP A1 UAGG),
                     # G-runs (hnRNP H/F), donor-like GGTA, U-runs
               ("GAA", 0.5), ("GGA", 0.3),
               ("TAG", -0.5), ("GGG", -0.4), ("GGTA", -0.3), ("TTT", -0.2)])


def build(features, classes):
    filters, V = [], []
    sp = CFG["site_pool"]

    def add(weight, bias, pool, start, end, v):
        filters.append(_filt(weight, bias, pool, start, end))
        V.append(v * (end - start) if pool == "mean" else v)   # mean -> sum over sites

    def site(pwm, pieces, start, end):
        # g(s) = sum_i v_i relu(s - thr_i): monotone, so max over sites of g = g(best site)
        for thr, v in pieces:
            add(pwm, -thr, sp, start, end, v)
        if CFG["decoy"] > 0:
            # competing decoys: f gets + c*g(best) - c*sum_sites g
            for thr, v in pieces:
                add(pwm, -thr, "max", start, end, CFG["decoy"] * v)
                add(pwm, -thr, "mean", start, end, -CFG["decoy"] * v)

    # ---- donor: g(s) = relu(s-3) - 0.7 relu(s-10)
    site(DONOR, CFG["donor_pieces"], 94, 142)   # 9-mer starts (exon end 99..140 -> 97..138)
    # ---- acceptor: same shape
    site(ACCEPTOR, CFG["acc_pieces"], 18, 64)   # 23-mer starts (exon start 41..81 -> 21..61)

    if CFG["central"]:
        add((CFG["central"] * COMP + 1.0)[None, :], 0.0, "mean", 66, 118, 1.0)

    # ---- exonic enhancer / silencer motifs, counted by exact match in the central exon
    for motif, v in CFG["motifs"]:
        w = np.zeros((len(motif), 4))
        for j, c in enumerate(motif):
            w[j, IDX[c]] = 1.0
        add(w, -(len(motif) - 1.0), "mean", 66, 118 - len(motif) + 1, CFG["motif_scale"] * v)

    if not CFG["anchored"]:
        return {"filters": filters, "V": np.array([V], dtype=float), "b": np.zeros(1)}

    # ---- exonic composition anchored on the real donor: exon -26..-4 then the 9-mer donor.
    # (K*donor + comp) - (K*donor), both gated on a real donor, leaves comp read at the true exon end.
    K, thr = 3.0, 5.0
    w_c = np.vstack([np.tile(COMP, (23, 1)), K * DONOR])
    w_d = np.vstack([np.zeros((23, 4)), K * DONOR])
    add(w_c, -K * thr, "mean", 71, 118, 1.0)
    add(w_d, -K * thr, "mean", 71, 118, -1.0)

    # ---- anchored on the real acceptor: acceptor -12..+3 then exon +4..+19
    K, thr = 3.0, 6.0
    acc16 = ACCEPTOR[8:]
    w_c = np.vstack([K * acc16, np.tile(COMP, (16, 1))])
    w_d = np.vstack([K * acc16, np.zeros((16, 4))])
    add(w_c, -K * thr, "mean", 26, 72, 1.0)
    add(w_d, -K * thr, "mean", 26, 72, -1.0)

    return {"filters": filters, "V": np.array([V], dtype=float), "b": np.zeros(1)}
