import numpy as np

# Hand-set model of log10(detected crossover density) in 10 Mb windows of male (sperm) meiosis.
# No fitting: all constants come from prior knowledge of the human male recombination landscape.

# Approximate training-window mean / SD of the raw features. Distance and chromosome length were
# derived from the hg38 chromosome layout (10 Mb tiling of the 13 training chromosomes, masking
# centromeres / acrocentric short arms), which reproduces the given 169 windows, median distance
# 30 Mb, max 112.2 Mb and median length 181.5 Mb.
DIST_MEAN, DIST_SD = 35.67, 30.24
LEN_MEAN, LEN_SD = 174.81, 61.34


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    W0 = np.zeros((1, n))
    b = np.zeros(1)

    # --- linear terms, in log10 units per training SD ---
    # GC-rich regions recombine more (Mb-scale GC / recombination correlation; PRDM9 motif is GC-rich).
    W0[0, idx["gc_fraction"]] = 0.10
    W0[0, idx["cpg_obs_exp"]] = 0.03
    W0[0, idx["prdm9_motif_hits_per_mb"]] = 0.03
    W0[0, idx["prdm9_max_relative_score"]] = 0.0
    # Smaller chromosomes have a higher per-Mb rate (obligate crossover): -0.0015 log10 per Mb of length.
    W0[0, idx["chromosome_length_mb"]] = -0.0015 * LEN_SD
    # Mild decline with distance from the nearest end beyond the telomeric zone
    # (interior / pericentromeric suppression in males): -0.002 log10 per Mb.
    W0[0, idx["distance_to_nearest_chromosome_end_mb"]] = -0.002 * DIST_SD
    # Assembly gaps dilute the per-reference-Mb density; poorly mappable (segdup / pericentromeric)
    # windows yield fewer detected, well-localized events.
    W0[0, idx["non_gap_fraction"]] = 0.03
    W0[0, idx["unique100_fraction"]] = 0.08

    # --- hidden layer: strong subtelomeric enrichment of male crossovers ---
    # T(d) = 0.025*relu(25 - d) + 0.06*relu(12 - d), d in Mb from the nearest chromosome end
    # (terminal window ~ +1.3 log10, d=10 ~ +0.5, d=20 ~ +0.13, flat beyond 25 Mb).
    knots = [(25.0, 0.025), (12.0, 0.060)]
    H = len(knots)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((1, H))
    j = idx["distance_to_nearest_chromosome_end_mb"]
    for h, (t, slope) in enumerate(knots):
        # relu(t - d) = DIST_SD * relu((t - DIST_MEAN)/DIST_SD - z)
        W1[h, j] = -1.0
        b1[h] = (t - DIST_MEAN) / DIST_SD
        W2[0, h] = slope * DIST_SD

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
