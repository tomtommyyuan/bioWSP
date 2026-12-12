import numpy as np

# Hand-set model of (log) detected crossover density in 10 Mb windows from single-sperm data (male meiosis).
# Output is a log-scale score; only its ordering matters.
#
# Training-set mean / SD of raw inputs, estimated from hg38 chromosome lengths with a 10 Mb tiling and
# knowledge of which windows the mask drops (reproduces 169 windows, median distance 30, max 112.19).
D_MEAN, D_SD = 35.6, 30.1      # distance_to_nearest_chromosome_end_mb
L_MEAN, L_SD = 174.8, 61.2     # chromosome_length_mb


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    W0 = np.zeros((1, n))
    b = np.zeros(1)
    W1, b1, W2 = [], [], []

    def linear_raw(name, mean, sd, slope):
        # adds slope * raw_value to the output
        W0[0, idx[name]] += slope * sd
        b[0] += slope * mean

    def hinge_raw(name, mean, sd, thresh, coef):
        # adds coef * relu(raw_value - thresh)
        w = np.zeros(n)
        w[idx[name]] = sd
        W1.append(w)
        b1.append(mean - thresh)
        W2.append(coef)

    # 1) Distance to the nearest chromosome end: in male meiosis crossovers pile up in the
    #    sub-telomeric ~10-20 Mb.  Piecewise-linear log-rate:
    #    slope -0.10/Mb on [0,10], -0.06 on [10,20], -0.04 on [20,30], -0.005 beyond 30 Mb.
    d = 'distance_to_nearest_chromosome_end_mb'
    linear_raw(d, D_MEAN, D_SD, -0.10)
    hinge_raw(d, D_MEAN, D_SD, 10.0, 0.04)
    hinge_raw(d, D_MEAN, D_SD, 20.0, 0.02)
    hinge_raw(d, D_MEAN, D_SD, 30.0, 0.035)

    # 2) Chromosome length: shorter chromosomes have higher per-Mb rates (obligate crossover),
    #    approx 0.5*log(50/L + 0.6), part of which the distance term already explains.
    Lname = 'chromosome_length_mb'
    linear_raw(Lname, L_MEAN, L_SD, -0.0035)
    hinge_raw(Lname, L_MEAN, L_SD, 100.0, 0.0023)

    # 3) Sequence composition (per training SD): GC-rich windows recombine more; PRDM9 motif
    #    density and CpG o/e add a little.  Best motif score is uninformative.
    W0[0, idx['gc_fraction']] += 0.40
    W0[0, idx['cpg_obs_exp']] += 0.05
    W0[0, idx['prdm9_motif_hits_per_mb']] += 0.08
    W0[0, idx['prdm9_max_relative_score']] += 0.0

    # 4) Assay surveyability: gaps and unmappable sequence lower detected events per reference Mb.
    W0[0, idx['non_gap_fraction']] += 0.05
    W0[0, idx['unique100_fraction']] += 0.08

    return {
        'W0': W0,
        'b': b,
        'W1': np.array(W1, dtype=float),
        'b1': np.array(b1, dtype=float),
        'W2': np.array(W2, dtype=float).reshape(1, -1),
    }
