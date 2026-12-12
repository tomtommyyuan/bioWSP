import numpy as np

# The model predicts a *log-scale* score for male (sperm) crossover density per window.
# Every term is written in raw (unstandardized) units and converted to the standardized
# input with assumed training means / SDs (prior knowledge of hg38, not fitted to data).
#
# Assumed training statistics (raw units):
#   distance to end: mean 35.5, sd 30.4  (computed from hg38 chromosome lengths, 10 Mb tiles,
#                                         approximate centromere mask; reproduces median 30 / max 112.2)
#   chromosome length: mean 174.7, sd 61.7 (same computation; reproduces median 181.5)
#   others: rough guesses from the ranges given in TASK.md.
STATS = {
    "gc_fraction": (0.410, 0.035),
    "cpg_obs_exp": (0.228, 0.040),
    "prdm9_motif_hits_per_mb": (3000.0, 900.0),
    "prdm9_max_relative_score": (0.962, 0.008),
    "chromosome_length_mb": (174.7, 61.7),
    "distance_to_nearest_chromosome_end_mb": (35.5, 30.4),
    "non_gap_fraction": (0.996, 0.012),
    "unique100_fraction": (0.985, 0.030),
}

# Linear effects on log(detected density), per raw unit.
RAW_LINEAR = {
    "gc_fraction": 5.0,                  # GC-rich (gene-dense) regions recombine more (~+0.17 per SD)
    "cpg_obs_exp": 2.0,                  # CpG-rich, open-chromatin regions (~+0.08 per SD)
    "prdm9_motif_hits_per_mb": 6e-5,     # PRDM9-A motif density, weak at 10 Mb scale (~+0.05 per SD)
    "prdm9_max_relative_score": 0.0,     # one best hit says little about a 10 Mb window
    "chromosome_length_mb": -0.0025,     # obligate crossover: shorter chromosomes have higher cM/Mb
    "distance_to_nearest_chromosome_end_mb": -0.006,  # slow decline toward chromosome middle
    "non_gap_fraction": 7.0,             # gaps -> less surveyable length, pericentromeric proximity
    "unique100_fraction": 3.0,           # segdups/unmappable -> fewer callable events, pericentromeric
}

# Sub-telomeric excess (male-specific): hinges relu(a - distance) with extra slope c per Mb.
# Total profile relative to d=30 Mb: d=0 -> +1.0, d=10 -> +0.45, d=20 -> +0.15, d>=30 -> linear only.
HINGES = [(10.0, 0.025), (20.0, 0.015), (30.0, 0.009)]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    W0 = np.zeros((1, n))
    b = np.zeros(1)
    for f, c in RAW_LINEAR.items():
        mu, sd = STATS[f]
        # c * raw = c * (mu + sd * z)
        W0[0, idx[f]] += c * sd
        b[0] += c * mu

    dname = "distance_to_nearest_chromosome_end_mb"
    mu, sd = STATS[dname]
    H = len(HINGES)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((1, H))
    for h, (a, c) in enumerate(HINGES):
        # relu(a - d) = sd * relu((a - mu)/sd - z)
        W1[h, idx[dname]] = -1.0
        b1[h] = (a - mu) / sd
        W2[0, h] = c * sd

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
