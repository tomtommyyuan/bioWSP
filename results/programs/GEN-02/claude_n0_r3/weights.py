import numpy as np

# Hand-set model of detected sperm crossover density per 10 Mb window (events / sperm / Mb).
#
#   density ~ base(chromosome length) + telomere(distance to nearest end)
#             + small sequence terms (GC, CpG o/e, PRDM9 motif density)
#             + small detectability terms (mappability, non-gap fraction)
#
# Piecewise-linear terms are built from ReLU hinges on the *raw* feature, reconstructed
# from the standardized input as raw = MU + SD * z, with MU/SD my own estimates of the
# training-window statistics (from hg38 chromosome lengths and the expected masked
# centromere / acrocentric windows; they match the stated medians and maxima).

# my estimates of the training mean / sd of the two features used non-linearly
MU_LEN, SD_LEN = 174.8, 61.3     # chromosome_length_mb
MU_DIST, SD_DIST = 35.7, 30.2    # distance_to_nearest_chromosome_end_mb


def _piecewise(knots, values):
    """Return (linear slope, intercept at x=0, [(knot, slope change)]) of the
    piecewise-linear interpolant through (knots, values), extrapolated linearly."""
    k = np.asarray(knots, float)
    v = np.asarray(values, float)
    slopes = np.diff(v) / np.diff(k)
    s0 = slopes[0]
    intercept = v[0] - s0 * k[0]
    hinges = [(k[i], slopes[i] - slopes[i - 1]) for i in range(1, len(slopes))]
    return s0, intercept, hinges


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    W0 = np.zeros((1, n))
    b = np.zeros(1)
    W1_rows, b1, W2 = [], [], []

    def add_curve(name, mu, sd, knots, values):
        nonlocal b
        j = idx[name]
        s0, c0, hinges = _piecewise(knots, values)
        # linear part: s0 * raw + c0 = s0*sd*z + s0*mu + c0
        W0[0, j] += s0 * sd
        b = b + s0 * mu + c0
        for knot, ds in hinges:
            row = np.zeros(n)
            row[j] = sd                 # relu(raw - knot) = relu(sd*z + mu - knot)
            W1_rows.append(row)
            b1.append(mu - knot)
            W2.append(ds)

    # 1) chromosome-level per-Mb rate: one obligate-ish crossover share spread over
    #    the chromosome, ~ 0.18/L + const (short chromosomes have higher cM/Mb,
    #    part of that is already carried by the telomere term below).
    Lk = [40.0, 50.0, 65.0, 85.0, 110.0, 140.0, 180.0, 250.0]
    add_curve('chromosome_length_mb', MU_LEN, SD_LEN, Lk,
              [0.18 / L + 0.0055 for L in Lk])

    # 2) male (sperm) crossovers pile up in sub-telomeric sequence and are scarce in
    #    the chromosome interior / around centromeres.
    dk = [0.0, 10.0, 20.0, 30.0, 50.0, 70.0, 115.0]
    dv = [0.0090, 0.0030, 0.0010, 0.0, -0.0008, -0.0013, -0.0020]
    add_curve('distance_to_nearest_chromosome_end_mb', MU_DIST, SD_DIST, dk, dv)

    # 3) sequence composition: GC-rich, CpG-rich, PRDM9-motif-rich DNA recombines more
    W0[0, idx['gc_fraction']] += 0.0010
    W0[0, idx['cpg_obs_exp']] += 0.0003
    W0[0, idx['prdm9_motif_hits_per_mb']] += 0.0004
    W0[0, idx['prdm9_max_relative_score']] += 0.0

    # 4) detectability: unmappable / gapped sequence cannot host detected events
    #    (also marks pericentromeric segmental-duplication blocks)
    W0[0, idx['unique100_fraction']] += 0.0004
    W0[0, idx['non_gap_fraction']] += 0.0002

    b = b + 0.0  # overall level ~ training median comes out of the curves

    return {
        'W0': W0,
        'b': np.asarray(b, float).reshape(1),
        'W1': np.array(W1_rows),
        'b1': np.array(b1, float),
        'W2': np.array(W2, float).reshape(1, -1),
    }
