"""Hand-set power model for cross-ancestry (EUR -> SAS) replication of GWAS leads.

score ~= ln E[|z_target|]
       = ln(|z_disc| - shrink)                      (winner's-curse-shrunk discovery signal)
       + 0.5 ln(2 p_t (1 - p_t)) - 0.5 ln(2 p_d (1 - p_d))   (allele-frequency / heterozygosity ratio)
       + small terms for the target sample size and for transferability.

Every input is standardized; raw-scale values are reconstructed with hand-estimated
means / SDs (derived from the percentile table in TASK.md and typical GWAS-lead
distributions), and the nonlinear pieces (log) are built as piecewise-linear ReLU hinges.
"""
import numpy as np

# Hand-estimated raw-scale (mean, sd) of the standardized inputs.
# abs_z: 1st pct ~5.5 at -0.69, median ~7 at -0.34  -> sd ~4.3, mean ~8.5 (99th ~26).
ABS_Z_MU, ABS_Z_SD = 8.5, 4.3
# MAF: 99th pct ~0.495, 1st pct ~0.01 (EUR) / ~0.002 (SAS).
MAF_D_MU, MAF_D_SD = 0.19, 0.152
MAF_T_MU, MAF_T_SD = 0.18, 0.1575

WINNERS_CURSE_SHIFT = 1.0  # E[true |z|] ~ |z| - shift near the threshold


def _hinges(g, knots, mu, sd, flat_top):
    """Piecewise-linear approximation of g(raw) on raw = mu + sd * x.

    Flat below the first knot; flat above the last knot if flat_top, else the last slope
    continues. Returns (list of (x_knot, coef)), constant), where
    f(x) = constant + sum coef * relu(x - x_knot).
    """
    xk = [(r - mu) / sd for r in knots]
    vals = [g(r) for r in knots]
    slopes = [(vals[i + 1] - vals[i]) / (xk[i + 1] - xk[i]) for i in range(len(knots) - 1)]
    units, prev = [], 0.0
    for i, s in enumerate(slopes):
        units.append((xk[i], s - prev))
        prev = s
    if flat_top:
        units.append((xk[-1], -prev))
    return units, vals[0]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n_in = len(features)
    pos = classes.index("replicated")

    W0 = np.zeros((2, n_in))
    b = np.zeros(2)
    hidden = []  # (feature index, x_knot, output coefficient)

    def add_curve(feat, units_const, scale):
        units, const = units_const
        b[pos] += scale * const
        for xk, c in units:
            hidden.append((idx[feat], xk, scale * c))

    # 1. Discovery strength, shrunk for winner's curse, on a log scale.
    z_knots = [5.4, 6.5, 8, 10, 13, 17, 22, 28, 36, 48, 65, 90, 130, 200]
    add_curve("abs_z_discovery",
              _hinges(lambda z: np.log(z - WINNERS_CURSE_SHIFT), z_knots,
                      ABS_Z_MU, ABS_Z_SD, flat_top=False), 1.0)

    # 2. Heterozygosity ratio: target MAF helps, discovery MAF (given z) costs.
    het = lambda m: 0.5 * np.log(2 * m * (1 - m))
    maf_knots = [0.002, 0.005, 0.01, 0.02, 0.04, 0.07, 0.12, 0.2, 0.3, 0.4, 0.5]
    add_curve("maf_target_marginal",
              _hinges(het, maf_knots, MAF_T_MU, MAF_T_SD, flat_top=True), 1.0)
    maf_knots_d = [0.005, 0.01, 0.02, 0.04, 0.07, 0.12, 0.2, 0.3, 0.4, 0.5]
    add_curve("maf_discovery",
              # tempered to -0.4 ln H_d: rare-in-EUR leads carry more winner's curse and
              # imputation noise, so their implied large betas are trusted a bit less.
              _hinges(het, maf_knots_d, MAF_D_MU, MAF_D_SD, flat_top=True), -0.8)

    # 3. Target sample size (0.5 * ln N_target), split between the two size inputs.
    W0[pos, idx["log10_n_target"]] += 0.08
    W0[pos, idx["log_effective_n_ratio"]] += -0.06

    # 4. Transferability: large frequency differences hint at differing LD / selection.
    W0[pos, idx["abs_af_difference"]] += -0.03

    # 5. Offset so the decision boundary sits near |z_disc| ~ 30 at equal MAF (needed to clear
    #    Bonferroni in a ~50x smaller sample). Ranking, hence AUPRC, is unaffected.
    b[pos] -= 3.4

    H = len(hidden)
    W1 = np.zeros((H, n_in))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (fi, xk, c) in enumerate(hidden):
        W1[h, fi] = 1.0
        b1[h] = -xk
        W2[pos, h] = c

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
