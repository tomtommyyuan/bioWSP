"""Hand-written splice donor detector (no training).

Core idea: a position weight matrix (PWM) of the human 5' splice site
(consensus  MAG|GURAGU), written as log-odds (nats) against human genome
background, scanned on both strands of the window in a narrow band around the
centre (where the exon-intron boundary of a positive window lies).  The best
match per strand is passed through a ReLU "staircase" that approximates
softplus(LLR - t0), so that summing the two strands approximates
log(1 + e^(LLR_fwd - t0) + e^(LLR_rev - t0)) -- the Bayesian log posterior odds
of "a donor sits near the centre on one of the two strands".
Weak secondary evidence: a wider band (in case the boundary is a few bp off the
exact centre) and overall G+C content (positive windows contain an exon and lie
in gene-dense, GC-richer DNA).
"""
import numpy as np

A, C, G, T = 0, 1, 2, 3
BG = np.array([0.295, 0.205, 0.205, 0.295])  # human genome base composition

# Donor-site base frequencies (A, C, G, T), gene strand, positions relative to
# the exon-intron boundary: -1 = last exon base, +1 = first intron base.
# Values follow the classic human donor consensus (Shapiro & Senapathy; Burge).
DONOR_FREQ = {
    -5: [0.27, 0.30, 0.24, 0.19],
    -4: [0.27, 0.35, 0.20, 0.18],
    -3: [0.33, 0.36, 0.18, 0.13],
    -2: [0.60, 0.13, 0.14, 0.13],
    -1: [0.09, 0.04, 0.79, 0.08],
    +1: [0.003, 0.003, 0.991, 0.003],
    +2: [0.004, 0.010, 0.003, 0.983],
    +3: [0.59, 0.03, 0.35, 0.03],
    +4: [0.70, 0.08, 0.12, 0.10],
    +5: [0.07, 0.06, 0.79, 0.08],
    +6: [0.16, 0.15, 0.19, 0.50],
    +7: [0.24, 0.17, 0.24, 0.35],
    +8: [0.25, 0.20, 0.22, 0.33],
}
POS = sorted(DONOR_FREQ)            # -5 .. +8 (no 0)
W = len(POS)                        # filter width 13
G_ROW = POS.index(+1)               # row of the intronic G (= 5)

CENTER = 300      # window index around which the first intronic base should lie
NARROW = 6        # +- tolerance (bp) for the main detector
WIDE = 30         # +- tolerance for the secondary detector


def donor_pwm():
    f = np.array([DONOR_FREQ[p] for p in POS], dtype=float)
    f = f / f.sum(axis=1, keepdims=True)
    llr = np.log(f / BG[None, :])
    return np.maximum(llr, -5.0)


def revcomp(w):
    # reverse rows, swap A<->T and C<->G (column order A C G T -> T G C A)
    return w[::-1, ::-1].copy()


def staircase(t0):
    """Knots/slopes so that sum_j s_j relu(x - k_j) ~= softplus(x - t0)."""
    knots = np.array([-4.0, -2.0, 0.0, 2.0, 4.0])
    sig = lambda z: 1.0 / (1.0 + np.exp(-z))
    mids = np.array([-3.0, -1.0, 1.0, 3.0])
    slopes = np.concatenate([sig(mids), [1.0]])          # slope on each interval
    inc = np.diff(np.concatenate([[0.0], slopes]))        # slope increments
    return t0 + knots, inc


def build(features, classes):
    fwd = donor_pwm()
    rev = revcomp(fwd)
    filters, v = [], []

    def band(row_of_anchor, tol, w):
        # start positions t such that the anchor base (row_of_anchor) sits in
        # CENTER - tol .. CENTER + tol (inclusive)
        s = CENTER - tol - row_of_anchor
        e = CENTER + tol - row_of_anchor + 1
        return max(0, s), min(601 - w, e)

    # Prior: donor anywhere in 2 strands x (2*NARROW+1) positions -> t0 = log(N)
    t0_narrow = np.log(2 * (2 * NARROW + 1))
    t0_wide = np.log(2 * (2 * WIDE + 1))

    for weight_mat, anchor in ((fwd, G_ROW), (rev, W - 1 - G_ROW)):
        for tol, t0, scale in ((NARROW, t0_narrow, 1.0), (WIDE, t0_wide, 0.35)):
            s, e = band(anchor, tol, W)
            knots, inc = staircase(t0)
            for k, a in zip(knots, inc):
                filters.append({"weight": weight_mat.copy(), "bias": float(-k),
                                "pool": "max", "start": int(s), "end": int(e)})
                v.append(scale * a)

    # G+C content over the whole window (mean pool of a width-1 filter -> GC fraction)
    filters.append({"weight": np.array([[0.0, 1.0, 1.0, 0.0]]), "bias": 0.0,
                    "pool": "mean", "start": 0, "end": 600})
    gc_w, gc_ref = 6.0, 0.42
    v.append(gc_w)

    v = np.array(v)
    i_no, i_yes = classes.index("no_donor"), classes.index("donor")
    V = np.zeros((2, len(filters)))
    b = np.zeros(2)
    V[i_yes] = v
    # score > 0  <=>  posterior odds of a central donor > 1 (log(1+1) = log 2)
    b[i_yes] = -np.log(2.0) - gc_w * gc_ref
    return {"filters": filters, "V": V, "b": b}
