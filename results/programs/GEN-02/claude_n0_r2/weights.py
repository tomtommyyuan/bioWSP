import numpy as np

# Hand-set model of (log) detected crossover-event density per 10 Mb window in a male (sperm) data set.
# prediction ~ log density = chromosome-size term + subtelomeric term + sequence/mappability terms.
#
# Approximate training mean / SD of the raw inputs, used only to map standardized inputs back to
# raw units so that hinges can be placed at biologically meaningful positions (Mb).
# d and L constants were derived by enumerating the hg38 10 Mb tiling of the 13 training chromosomes
# (169 windows; this reproduces the stated medians 30 Mb and 181.5 Mb and max 112.2 Mb).
MU_D, SD_D = 35.67, 30.2      # distance_to_nearest_chromosome_end_mb
MU_L, SD_L = 174.8, 61.2      # chromosome_length_mb
# rough guesses for the others (only enter linearly, so they only scale the coefficients)
SD_GUESS = {
    "gc_fraction": 0.033,
    "cpg_obs_exp": 0.04,
    "prdm9_motif_hits_per_mb": 800.0,
    "prdm9_max_relative_score": 0.008,
    "non_gap_fraction": 0.012,
    "unique100_fraction": 0.03,
}


def _log_len_term(L):
    return -0.5 * np.log(L)


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    W0 = np.zeros((1, n))
    b = np.zeros(1)
    rows_W1, rows_b1, w2 = [], [], []

    def hinge(feat, mu, sd, knot, coef):
        """add coef * relu(raw - knot) where raw = mu + sd * z."""
        w = np.zeros(n)
        w[idx[feat]] = sd
        rows_W1.append(w)
        rows_b1.append(mu - knot)
        w2.append(coef)

    def linear_raw(feat, mu, sd, coef):
        """add coef * raw."""
        W0[0, idx[feat]] += coef * sd
        b[0] += coef * mu

    # ---- 1. subtelomeric enrichment of male crossovers (log scale), piecewise linear in d (Mb) ----
    # values: d=0 -> +1.10, d=10 -> +0.50, d=20 -> +0.20, d=30 -> +0.05, d=60 -> -0.10, flat beyond.
    d = "distance_to_nearest_chromosome_end_mb"
    b[0] += 1.10
    linear_raw(d, MU_D, SD_D, -0.06)
    hinge(d, MU_D, SD_D, 10.0, 0.03)
    hinge(d, MU_D, SD_D, 20.0, 0.015)
    hinge(d, MU_D, SD_D, 30.0, 0.01)
    hinge(d, MU_D, SD_D, 60.0, 0.005)

    # ---- 2. chromosome size: smaller chromosomes have more crossovers per Mb (~ -0.5 ln L) ----
    Lf = "chromosome_length_mb"
    knots = [40.0, 65.0, 90.0, 140.0, 200.0, 260.0]
    vals = [_log_len_term(k) for k in knots]
    slopes = [(vals[i + 1] - vals[i]) / (knots[i + 1] - knots[i]) for i in range(len(knots) - 1)]
    b[0] += vals[0] - slopes[0] * knots[0]
    linear_raw(Lf, MU_L, SD_L, slopes[0])
    for i in range(1, len(slopes)):
        hinge(Lf, MU_L, SD_L, knots[i], slopes[i] - slopes[i - 1])

    # ---- 3. sequence composition (per training SD) ----
    W0[0, idx["gc_fraction"]] += 0.20               # GC-rich DNA is recombinogenic in males
    W0[0, idx["cpg_obs_exp"]] += 0.05
    W0[0, idx["prdm9_motif_hits_per_mb"]] += 0.08   # more PRDM9 (allele A) binding sites
    W0[0, idx["prdm9_max_relative_score"]] += 0.0

    # ---- 4. detectability: gaps and poorly mappable (segmental duplication) sequence ----
    W0[0, idx["non_gap_fraction"]] += 4.0 * SD_GUESS["non_gap_fraction"]
    W0[0, idx["unique100_fraction"]] += 3.0 * SD_GUESS["unique100_fraction"]

    return {
        "W0": W0,
        "b": b,
        "W1": np.array(rows_W1),
        "b1": np.array(rows_b1),
        "W2": np.array(w2).reshape(1, -1),
    }
