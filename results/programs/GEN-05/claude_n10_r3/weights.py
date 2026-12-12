import numpy as np

# Hand-set weights (no fitting). All inputs are standardized; the score is
# logits[1] - logits[0], so every weight is written into the ld_retained row and
# the ld_not_retained row is left at zero.
#
# Core idea: r^2 between two biallelic variants is bounded by their marginal
# frequencies.  For coupled alleles with frequencies p <= q,
#     r^2_max = p (1 - q) / (q (1 - p)),
# so r^2 >= 0.8 in Africans requires |q - p| <~ 0.2 p (1 - p).  The African
# marginal frequencies are given, so this bound is a near-deterministic filter.
# Among pairs that pass it, retention depends on how far the frequencies are
# from the bound and on recombination (distance) and the strength of the
# European LD.

# ---- scale assumptions (from the standardized ranges in TASK.md) ----------
# maf_target ~ uniform on [0.05, 0.5]: sd ~0.13, range +-1.67 sd.
# af_target  ~ on [0.05, 0.95] over ~3.6 sd: sd ~0.25.
# Allowed |dMAF| in maf-sd units: c(z) ~ 0.25 + 0.09 * mean_maf_z
#   (0.10 at MAF 0.05, 0.25 at the mean, 0.40 at MAF 0.5).
# In af-sd units the same cap is ~half as large: 0.13 + 0.045 * mean_maf_z.
C0_MAF, C1_MAF = 0.25, 0.09
C0_AF, C1_AF = 0.13, 0.045
GATE = 0.5          # how much European |af difference| switches off af-based penalty
GATE_OFFSET = 0.33  # standardized value of a typical same-coupling pair

GRADED_MAF = -5.0   # slope per maf-sd unit of |dMAF| below the cap
MID_MAF = -6.0      # extra slope beyond 0.5 * cap (penalty relative to the cap)
HARD_MAF = -12.0    # extra slope beyond the cap
GRADED_AF = -4.5
MID_AF = -6.0
HARD_AF = -12.0
QUARTER_MAF = -4.0  # extra slope beyond 0.25 * cap (makes the grading cap-relative)
QUARTER_AF = -4.0

LINEAR = {
    # Stronger LD in Europeans -> more of the shared haplotype survives elsewhere.
    "source_r2": 0.7,
    # African haplotypes carry more historical recombination: LD decays over
    # shorter distances.
    "log1p_distance_bp": -0.8,
    # Big frequency shifts between populations signal drift / different
    # haplotype backgrounds.
    "abs_af_shift_index": -0.2,
    "abs_af_shift_tag": -0.2,
    # Recurrent (CpG) transitions break haplotype sharing slightly.
    "is_transition_index": -0.03,
    "is_transition_tag": -0.03,
}


def _hidden_units():
    units = []  # (input weights, bias, output weight)
    for sign in (1.0, -1.0):
        a, t = "maf_target_index", "maf_target_tag"
        # graded |dMAF|
        units.append(({a: sign, t: -sign}, 0.0, GRADED_MAF))
        # hinges at fraction f of the MAF-dependent cap c(z) = C0 + C1*mean_z
        for frac, w in ((0.25, QUARTER_MAF), (0.5, MID_MAF), (1.0, HARD_MAF)):
            c1 = frac * C1_MAF / 2.0
            units.append(({a: sign - c1, t: -sign - c1}, -frac * C0_MAF, w))
        # coded-allele frequency version, gated off when the European coded
        # frequencies disagree (alleles pair up the other way round)
        ai, at = "af_target_index", "af_target_tag"
        gate = {"abs_af_difference_source": -GATE}
        units.append(({ai: sign, at: -sign, **gate}, -GATE * GATE_OFFSET, GRADED_AF))
        for frac, w in ((0.25, QUARTER_AF), (0.5, MID_AF), (1.0, HARD_AF)):
            c1 = frac * C1_AF / 2.0
            units.append(({ai: sign, at: -sign, a: -c1, t: -c1, **gate},
                          -frac * C0_AF - GATE * GATE_OFFSET, w))
    return units


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("ld_retained")
    d = len(features)
    W0 = np.zeros((2, d))
    b = np.zeros(2)
    for name, w in LINEAR.items():
        W0[pos, idx[name]] = w
    units = _hidden_units()
    H = len(units)
    W1 = np.zeros((H, d))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (ws, bias, wout) in enumerate(units):
        for name, w in ws.items():
            W1[h, idx[name]] += w
        b1[h] = bias
        W2[pos, h] = wout
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
