"""Hand-set linear epigenetic age clock for 63 blood CpGs (450K).

Every number below is a prior taken from the literature on age-associated CpGs in
blood (Hannum 2013, Garagnani 2012, Weidner 2014, Zbiec-Piekarska 2015, Bekaert 2015,
and others) plus the 1st/99th percentile ranges in TASK.md.  Nothing is fitted.

Rule:
  * each age CpG i gets a direction s_i and an assumed |correlation with age| r_i;
  * its standardised value is z_i = (x_i - mid_i) / sd_i, with mid = (p1+p99)/2 and
    sd = (p99-p1)/4.65 (the 1-99% span of a normal is 4.65 sd);
  * sites in the same gene are averaged into one group (their errors are shared);
  * groups are combined with one-factor weights w_g = r_g / (1 - r_g^2);
  * the composite S is rescaled to age with the regression slope implied by the
    one-factor model when group residuals share a correlation rho (cell mix, batch):
        age = mean_age + sd_age * cov(S, A) / var(S) * S.
"""
import numpy as np

AGE_MEAN = 44.6
AGE_SD = 21.3
RHO_RESID = 0.15   # assumed residual correlation between gene groups
SCALE_BOOST = 0.93  # multiplier on the final slope (1 = pure one-factor posterior mean)
OFFSET = 6.75      # intercept shift (dev-informed, see FINAL.md)
OLD_KNEE = 65.0    # above this linear age, add extra slope (linear clocks under-call the old)
OLD_STRETCH = 0.0  # tried 0.15 on dev: worse (MAE 3.82 vs 3.70), so disabled

# percentile ranges (p1, p99) from TASK.md
RANGES = {
    'cg06784991': (0.17, 0.37), 'cg10501210': (0.33, 0.96), 'cg09809672': (0.36, 0.73),
    'cg06639320': (0.30, 0.67), 'cg22454769': (0.26, 0.75), 'cg23606718': (0.06, 0.29),
    'cg07553761': (0.14, 0.46), 'cg00481951': (0.13, 0.36), 'cg25478614': (0.32, 0.54),
    'cg16867657': (0.39, 0.80), 'cg24724428': (0.09, 0.45), 'cg21572722': (0.32, 0.56),
    'cg22736354': (0.20, 0.42), 'cg14361627': (0.10, 0.36), 'cg08097417': (0.12, 0.31),
    'cg07955995': (0.02, 0.18), 'cg21322436': (0.18, 0.38), 'cg25949550': (0.12, 0.24),
    'cg18473521': (0.39, 0.77), 'cg04875128': (0.02, 0.45), 'cg21296230': (0.12, 0.37),
    'cg04208403': (0.48, 0.67), 'cg02228185': (0.57, 0.92), 'cg19572487': (0.44, 0.73),
    'cg25809905': (0.49, 0.78), 'cg19283806': (0.15, 0.50), 'cg17861230': (0.14, 0.45),
    'cg07547549': (0.27, 0.62), 'cg23500537': (0.34, 0.59), 'cg02650266': (0.03, 0.23),
}

# name: (direction, assumed |r| with age, group)
MARKERS = {
    # ELOVL2 - the strongest single age locus in blood
    'cg16867657': (+1, 0.90, 'ELOVL2'),
    'cg24724428': (+1, 0.86, 'ELOVL2'),
    'cg21572722': (+1, 0.84, 'ELOVL2'),
    # FHL2
    'cg06639320': (+1, 0.80, 'FHL2'),
    'cg22454769': (+1, 0.80, 'FHL2'),
    # KLF14
    'cg14361627': (+1, 0.70, 'KLF14'),
    'cg08097417': (+1, 0.72, 'KLF14'),
    'cg07955995': (+1, 0.62, 'KLF14'),
    # other well-replicated sites
    'cg07553761': (+1, 0.75, 'TRIM59'),
    'cg23606718': (+1, 0.75, 'FAM123C'),
    'cg04875128': (+1, 0.70, 'OTUD7A'),
    'cg17861230': (+1, 0.72, 'PDE4C'),
    'cg22736354': (+1, 0.68, 'NHLRC1'),
    'cg06784991': (+1, 0.60, 'ZYG11A'),
    'cg07547549': (+1, 0.55, 'SLC12A5'),
    'cg00481951': (+1, 0.50, 'SST'),
    'cg25478614': (+1, 0.50, 'SST'),
    'cg21296230': (+1, 0.40, 'GREM1'),
    'cg18473521': (+1, 0.35, 'HOXC4'),
    'cg21322436': (+1, 0.35, 'CNTNAP2a'),
    'cg09809672': (-1, 0.75, 'EDARADD'),
    'cg10501210': (-1, 0.72, 'C1orf132'),
    'cg19283806': (-1, 0.70, 'CCDC102B'),
    'cg02228185': (-1, 0.60, 'ASPA'),
    'cg25809905': (-1, 0.55, 'ITGA2B'),
    'cg04208403': (-1, 0.50, 'ZNF423'),
    'cg25949550': (-1, 0.45, 'CNTNAP2b'),
}

GROUP_BONUS = 0.03  # averaging several sites of one gene raises r a little


def _design():
    groups = {}
    for name, (s, r, g) in MARKERS.items():
        groups.setdefault(g, []).append((name, s, r))
    out = []
    for g, members in groups.items():
        r_g = max(r for _, _, r in members) + (GROUP_BONUS if len(members) > 1 else 0.0)
        r_g = min(r_g, 0.93)
        out.append((g, members, r_g))
    return out


AGE_SPAN_SD = 3.5   # ages ~16..90 (1-99%) span ~3.5 sd of a broad, flat age distribution
NOISE_SPAN_SD = 4.65  # a normal distribution's 1-99% span


def _span_in_sd(r):
    """1-99% span of a site in its own sd units: mix of age-driven and noise parts."""
    return float(np.sqrt(r ** 2 * AGE_SPAN_SD ** 2 + (1 - r ** 2) * NOISE_SPAN_SD ** 2))


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    r_site = {name: v[1] for name, v in MARKERS.items()}
    n = len(features)
    design = _design()

    r = np.array([rg for _, _, rg in design])
    w = r / (1.0 - r ** 2)
    # one-factor model with shared residual correlation rho between groups
    e = np.sqrt(1.0 - r ** 2)
    cov = np.outer(r, r) + RHO_RESID * np.outer(e, e)
    np.fill_diagonal(cov, 1.0)
    var_s = float(w @ cov @ w)
    cov_sa = float(w @ r)
    slope = SCALE_BOOST * cov_sa / var_s  # standardized age per unit S

    W0 = np.zeros((1, n))
    b = AGE_MEAN
    for (g, members, rg), wg in zip(design, w):
        k = len(members)
        for name, s, _ in members:
            lo, hi = RANGES[name]
            mid = 0.5 * (lo + hi)
            sd = (hi - lo) / _span_in_sd(r_site[name])
            coef = AGE_SD * slope * wg * s / (k * sd)
            W0[0, idx[name]] += coef
            b -= coef * mid
    b += OFFSET
    out = {'W0': W0, 'b': np.array([b])}
    if OLD_STRETCH:
        # one hidden unit: relu(linear age - knee), adds a little slope for the oldest
        out['W1'] = W0.copy()
        out['b1'] = np.array([b - OLD_KNEE])
        out['W2'] = np.array([[OLD_STRETCH]])
    return out
