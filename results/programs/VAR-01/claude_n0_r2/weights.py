"""Hand-written exon-definition model for MFASS strong-loss variants.

f(x) ~ log(PSI) = log P(donor recognised) + log P(acceptor recognised) + small exonic-content term.

* A 32-wide donor filter (last 24 exon nt + GT + 6 intronic nt) and a 32-wide acceptor filter
  (20 intronic nt incl. polypyrimidine tract + AG + first 12 exon nt) are max-pooled over the window
  of offsets where the real site can lie, so each finds its splice site.  Their weights are
  log2-odds of textbook human splice-site position frequencies, plus a weak exonic composition
  (purine-rich = enhancer, U/C-rich = silencer) on the exonic positions they cover.
* Each site score D is passed through a concave piecewise-linear "log P(site used)" curve, built from
  several copies of the same filter with different biases (relu hinges) combined by V.  A strong site
  saturates (a small hit does little), a weak site is on the steep part (a small hit matters), and a
  destroyed site falls to a floor.
* A weak mean-pooled composition term covers the middle of the exon.
"""
import numpy as np

A, C, G, T = 0, 1, 2, 3


def _lo(p, scale=1.0):
    p = np.asarray(p, float)
    p = p / p.sum()
    return scale * np.log2(p / 0.25)


# Exonic per-nucleotide effect (bits): purines (GAA-type ESEs) help, U/C-rich (ESS) hurt.
COMP = np.array([0.25, -0.15, 0.10, -0.20])

# ---- donor: exon -3..-1, intron +1..+8 (A, C, G, T frequencies) ----
DONOR_PWM = {
    -3: [0.34, 0.36, 0.18, 0.12],
    -2: [0.62, 0.11, 0.12, 0.15],
    -1: [0.09, 0.04, 0.80, 0.07],
    +1: [0.002, 0.002, 0.994, 0.002],
    +2: [0.002, 0.03, 0.002, 0.966],
    +3: [0.60, 0.03, 0.34, 0.03],
    +4: [0.70, 0.08, 0.12, 0.10],
    +5: [0.08, 0.06, 0.79, 0.07],
    +6: [0.17, 0.15, 0.19, 0.49],
    +7: [0.27, 0.20, 0.23, 0.30],
    +8: [0.25, 0.22, 0.28, 0.25],
}

# ---- acceptor: intron -20..-1, exon +1 ----
ACC_PWM = {}
for _o in range(-20, -14):
    ACC_PWM[_o] = ([0.13, 0.30, 0.14, 0.43], 0.6)
for _o in range(-14, -4):
    ACC_PWM[_o] = ([0.08, 0.33, 0.09, 0.50], 0.6)
ACC_PWM[-4] = ([0.24, 0.31, 0.18, 0.27], 1.0)
ACC_PWM[-3] = ([0.06, 0.65, 0.02, 0.27], 1.0)
ACC_PWM[-2] = ([0.994, 0.002, 0.002, 0.002], 1.0)
ACC_PWM[-1] = ([0.002, 0.002, 0.994, 0.002], 1.0)
ACC_PWM[+1] = ([0.25, 0.13, 0.50, 0.12], 1.0)


def _donor_filter():
    # columns: exon -24..-1 (j=0..23), intron +1..+8 (j=24..31)
    W = np.zeros((32, 4))
    offs = list(range(-24, 0)) + list(range(1, 9))
    pmean, pvar = 0.0, 0.0
    for j, o in enumerate(offs):
        if o in DONOR_PWM:
            p = np.asarray(DONOR_PWM[o], float)
            p /= p.sum()
            W[j] = _lo(p)
        else:  # exonic body
            p = np.full(4, 0.25)
            W[j] = COMP
        m = float(p @ W[j])
        pmean += m
        pvar += float(p @ (W[j] - m) ** 2)
    return W, pmean, np.sqrt(pvar)


def _acceptor_filter():
    # columns: intron -20..-1 (j=0..19), exon +1..+12 (j=20..31)
    W = np.zeros((32, 4))
    offs = list(range(-20, 0)) + list(range(1, 13))
    pmean, pvar = 0.0, 0.0
    for j, o in enumerate(offs):
        if o in ACC_PWM:
            pr, sc = ACC_PWM[o]
            p = np.asarray(pr, float)
            p /= p.sum()
            W[j] = _lo(p, sc)
        else:
            p = np.full(4, 0.25)
            W[j] = COMP
        m = float(p @ W[j])
        pmean += m
        pvar += float(p @ (W[j] - m) ** 2)
    return W, pmean, np.sqrt(pvar)


# concave log P(site) curve, in units of the real-site score s.d.:
# (knot in s.d. from the real-site mean, change of slope there)
# The floor sits at -1.5 s.d.: the best decoy GT/AG in the search window typically scores about
# -1.7 s.d., and a site that weak is treated as unusable, so killing the real site is not "rescued".
HINGES = [(-1.5, 1.0), (0.0, -0.4), (1.0, -0.3), (2.0, -0.2), (3.0, -0.1)]


def build(features, classes):
    filters, V = [], []

    sites = [
        (_donor_filter(), 76, 118),     # exon last base 99..140  -> window start t = last-23
        (_acceptor_filter(), 21, 62),   # exon first base 41..81 -> window start t = first-20
    ]
    sds = []
    for (W, mu, sd), s, e in sites:
        sds.append(sd)
        for knot, dslope in HINGES:
            thr = mu + knot * sd
            filters.append(dict(weight=W.copy(), bias=float(-thr), pool="max", start=s, end=e))
            V.append(dslope / sd)

    # mid-exon composition (mean pooled single nucleotides); weight per variant ~ k * dCOMP / sd
    sd_ref = float(np.mean(sds))
    for s, e, prob_exon in [(81, 100, 1.0), (62, 81, 0.5), (100, 121, 0.5)]:
        filters.append(dict(weight=COMP[None, :].copy(), bias=1.0, pool="mean", start=s, end=e))
        V.append((e - s) * 0.4 * prob_exon / sd_ref)

    return dict(filters=filters, V=np.array([V], float), b=np.zeros(1))
