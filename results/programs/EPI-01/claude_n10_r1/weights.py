import numpy as np

# Hand-set linear age predictor from blood DNA methylation.
#
# Each age-associated CpG gets a prior correlation r with age (sign = direction of change
# with age, magnitude = how tightly it tracks age in published blood studies: ELOVL2, FHL2,
# KLF14, TRIM59, C1orf132/MIR29B2CHG, EDARADD, PDE4C, ASPA, ITGA2B, OTUD7A, ...).
# Sites are standardised with the 1st-99th percentile range given in TASK.md, combined with
# weights ~ r/(1-r^2) under a simple "age factor + noise" model (noise correlated within a
# gene cluster), and the composite is put on the age scale by the closed-form best linear
# predictor implied by those same priors. Smoking-panel sites get weight 0.

AGE_MEAN = 44.6
AGE_SD = 21.3
RANGE_TO_SD = 4.2      # 1st-99th percentile span / SD for an age-driven, roughly uniform spread
WITHIN_GROUP_RHO = 0.5  # assumed residual correlation of neighbouring CpGs
# Output calibration, chosen from three dev-set scores (see FINAL.md): the prior-based
# composite was ~8 y too low (percentile midpoints != means) and ~1.3x too spread out.
SHIFT = 8.0             # years added to every prediction
SCALE = 0.8           # stretch of predictions around AGE_MEAN

# name: (p1, p99, prior r with age, group)
SITES = {
    # ELOVL2 promoter island: the strongest blood age marker known
    "cg16867657": (0.39, 0.80, 0.90, "ELOVL2"),
    "cg24724428": (0.09, 0.45, 0.85, "ELOVL2"),
    "cg21572722": (0.32, 0.56, 0.80, "ELOVL2"),
    # FHL2
    "cg06639320": (0.30, 0.67, 0.80, "FHL2"),
    "cg22454769": (0.26, 0.75, 0.80, "FHL2"),
    # C1orf132 / MIR29B2CHG (hypomethylates with age)
    "cg10501210": (0.33, 0.96, -0.78, "C1orf132"),
    # TRIM59
    "cg07553761": (0.14, 0.46, 0.75, "TRIM59"),
    # KLF14
    "cg14361627": (0.10, 0.36, 0.72, "KLF14"),
    "cg08097417": (0.12, 0.31, 0.70, "KLF14"),
    "cg07955995": (0.02, 0.18, 0.62, "KLF14"),
    # EDARADD (hypomethylates with age)
    "cg09809672": (0.36, 0.73, -0.72, "EDARADD"),
    # PDE4C, ASPA, ITGA2B (Weidner 3-CpG)
    "cg17861230": (0.14, 0.45, 0.72, "PDE4C"),
    "cg02228185": (0.57, 0.92, -0.58, "ASPA"),
    "cg25809905": (0.49, 0.78, -0.50, "ITGA2B"),
    # other Hannum / Horvath / forensic panel sites
    "cg04875128": (0.02, 0.45, 0.65, "OTUD7A"),
    "cg23606718": (0.06, 0.29, 0.68, "FAM123C"),
    "cg06784991": (0.17, 0.37, 0.55, "ZYG11A"),
    "cg22736354": (0.20, 0.42, 0.62, "NHLRC1"),
    "cg19283806": (0.15, 0.50, -0.62, "CCDC102B"),
    "cg07547549": (0.27, 0.62, 0.55, "SLC12A5"),
    "cg21296230": (0.12, 0.37, 0.55, "GREM1"),
    "cg00481951": (0.13, 0.36, 0.55, "SST"),
    "cg25478614": (0.32, 0.54, 0.50, "SST"),
    "cg02650266": (0.03, 0.23, 0.50, "chr4"),
    "cg18473521": (0.39, 0.77, 0.45, "HOXC4"),
    "cg25949550": (0.12, 0.24, -0.45, "CNTNAP2"),
}


def _model_weights():
    names = list(SITES)
    r = np.array([SITES[n][2] for n in names])
    groups = [SITES[n][3] for n in names]
    noise_var = 1.0 - r ** 2
    # z_i = r_i * a + e_i,  a = standardised age,  Var(e_i) = 1 - r_i^2
    C = np.diag(noise_var)
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j and groups[i] == groups[j]:
                C[i, j] = WITHIN_GROUP_RHO * np.sqrt(noise_var[i] * noise_var[j])
    # Best linear predictor of a from z under these priors: Sigma^-1 r (Sigma = r r^T + C)
    Sigma = np.outer(r, r) + C
    beta = np.linalg.solve(Sigma, r)
    return names, beta


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    names, beta = _model_weights()
    W0 = np.zeros((1, len(features)))
    b = AGE_MEAN
    for n, bz in zip(names, beta):
        p1, p99, _, _ = SITES[n]
        mid = 0.5 * (p1 + p99)
        sd = (p99 - p1) / RANGE_TO_SD
        w = SCALE * AGE_SD * bz / sd  # years per unit beta
        W0[0, idx[n]] = w
        b -= w * mid
    b += SHIFT
    return {"W0": W0, "b": np.array([b], dtype=float)}
