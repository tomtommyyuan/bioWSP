import numpy as np


def build(features, classes):
    """Hand-written ensemble of age-associated blood methylation sites."""
    idx = {name: i for i, name in enumerate(features)}
    w0 = np.zeros((1, len(features)), dtype=np.float64)
    # A convex inverse accommodates slowing methylation gains in older age.
    # Hand-set age curve: 150 * beta**2 - 10; beta .4/.6/.8 -> 14/44/86.
    # Piecewise-linear interpolation represents this curve using ReLUs.
    knots = np.array([0.0, .35, .40, .45, .50, .55, .60,
                      .65, .70, .75, .80, .85, 1.0])
    ages = 150.0 * knots**2 - 10.0
    slopes = np.diff(ages) / np.diff(knots)
    core_share = 0.85
    primary_share = core_share * 0.30
    w0[0, idx["cg16867657"]] = primary_share * slopes[0]
    intercept = primary_share * ages[0]
    # Each secondary clock maps its reported beta range to about 15--90.
    # Shares favor the best established markers and limit correlated probes.
    secondary = [
        ("cg24724428", .05, 210.0, -4.0),   # ELOVL2
        ("cg21572722", .05, 310.0, -84.0),  # ELOVL2
        ("cg06639320", .10, 200.0, -45.0),  # FHL2
        ("cg22454769", .10, 150.0, -24.0),  # FHL2
        ("cg07553761", .15, 230.0, -17.0),  # TRIM59
        ("cg17861230", .05, 240.0, -19.0),  # PDE4C
        ("cg14361627", .10, 290.0, -14.0),  # KLF14, age hypermethylation
        ("cg10501210", .10, -120.0, 130.0), # C1orf132, age hypomethylation
    ]
    for name, share, slope, bias in secondary:
        share *= core_share
        w0[0, idx[name]] += share * slope
        intercept += share * bias
    # Independent hypomethylating loci from small published blood clocks.
    for name, slope, bias in [
        ("cg02228185", -210.0, 208.0),  # ASPA
        ("cg25809905", -260.0, 218.0),  # ITGA2B
        ("cg09809672", -200.0, 160.0),  # EDARADD
    ]:
        w0[0, idx[name]] += .05 * slope
        intercept += .05 * bias
    w1 = np.zeros((len(knots) - 2, len(features)), dtype=np.float64)
    w1[:, idx["cg16867657"]] = 1.0
    # A modest, hand-set expansion counters compression from averaging
    # noisy individual clocks calibrated to methylation percentile ranges.
    # Center at the training age mean supplied in TASK.md; no data are read.
    expansion = 1.20
    age_center = 44.6
    return {"W0": expansion * w0,
            "b": np.array([age_center + expansion * (intercept - age_center)]),
            "W1": w1, "b1": -knots[1:-1],
            "W2": (expansion * primary_share * np.diff(slopes)).reshape(1, -1)}
