import numpy as np

# Hand-set model of detected crossover-event density (sperm, 10 Mb windows).
# The output is on a roughly log-density scale (only the ranking matters).
#
# Inputs arrive standardized with the *training* mean/SD, which are not given.
# Below are my estimates of those (from the min/median/max table in TASK.md and
# from the known chromosome composition of the training set), used only to turn
# thresholds written in raw units into thresholds on the standardized inputs.
EST = {
    'gc_fraction': (0.410, 0.035),
    'cpg_obs_exp': (0.228, 0.040),
    'prdm9_motif_hits_per_mb': (3000.0, 900.0),
    'prdm9_max_relative_score': (0.963, 0.009),
    'chromosome_length_mb': (175.0, 55.0),
    'distance_to_nearest_chromosome_end_mb': (33.0, 25.0),
    'non_gap_fraction': (0.995, 0.013),
    'unique100_fraction': (0.982, 0.030),
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)

    W0 = np.zeros((1, n))
    b = np.zeros(1)
    rows, biases, outs = [], [], []

    def linear_raw(name, slope):
        """Add slope * raw_value (up to a constant) to the output."""
        m, s = EST[name]
        W0[0, idx[name]] += slope * s

    def hinge_raw(name, sign, thresh, out_w):
        """Add out_w * relu(sign * (raw - thresh)) to the output."""
        m, s = EST[name]
        r = np.zeros(n)
        r[idx[name]] = sign * s           # sign * (m + s z - t) = sign*s*z + sign*(m - t)
        rows.append(r)
        biases.append(sign * (m - thresh))
        outs.append(out_w)

    D = 'distance_to_nearest_chromosome_end_mb'
    L = 'chromosome_length_mb'

    # 1. Male (sperm) crossovers pile up in the subtelomeric ~20-30 Mb of every arm
    #    and are scarce in chromosome interiors / near centromeres.
    #    d=0: +1.3, d=10: +0.6, d=20: +0.2, d>=30: 0, then a gentle further decline.
    hinge_raw(D, -1.0, 20.0, 0.05)    # relu(20 - d)
    hinge_raw(D, -1.0, 30.0, 0.0133)  # relu(30 - d)
    hinge_raw(D, -1.0, 10.0, 0.0167)  # extra lift for the terminal window
    linear_raw(D, -0.018)         # continuing slow fall into the interior

    # 2. Chromosome size: obligate crossover => higher cM/Mb on short chromosomes
    #    (rate ~ 0.75 + 50/L cM/Mb in males).
    linear_raw(L, -0.0016)
    hinge_raw(L, -1.0, 130.0, 0.0040)  # relu(130 - L)

    # 3. Sequence composition: recombination at Mb scale tracks GC / CpG richness
    #    and density of PRDM9 binding motifs (which are GC-rich).
    W0[0, idx['gc_fraction']] += 0.10
    W0[0, idx['cpg_obs_exp']] += 0.05
    W0[0, idx['prdm9_motif_hits_per_mb']] += 0.05

    # 4. Reference quality: assembly gaps and poorly mappable sequence (segdups,
    #    pericentromeric satellites) both suppress crossovers and hide events
    #    from the assay, and gaps shrink the effective length of the window.
    hinge_raw('unique100_fraction', -1.0, 0.985, 5.0 * -1.0)   # -5 * relu(0.985 - u)
    hinge_raw('non_gap_fraction', -1.0, 0.999, 6.0 * -1.0)     # -6 * relu(0.999 - g)

    W1 = np.array(rows)
    b1 = np.array(biases)
    W2 = np.array(outs)[None, :]
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
