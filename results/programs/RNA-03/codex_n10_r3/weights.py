import numpy as np


def build(features, classes):
    """Hand-set RBFOX2 recognition; no learned parameters."""
    filters = []
    coefficients = []

    def exact(motif, coefficient, pool="max", start=0, end=None):
        width = len(motif)
        if end is None:
            end = 102 - width
        weight = np.zeros((width, 4), dtype=float)
        for j, base in enumerate(motif):
            weight[j, "ACGU".index(base)] = 1.0
        filters.append(dict(weight=weight, bias=1.0 - width,
                            pool=pool, start=start, end=end))
        coefficients.append(coefficient * (end - start)
                            if pool == "mean" else coefficient)

    # A preceding U strengthens the recognized GCAUG core.
    exact("GCAUG", 1.6)
    exact("UGCAUG", 1.4)
    exact("GCAUG", 0.35, pool="mean")
    exact("UGCAUG", 0.25, pool="mean")

    # Weak recognition of near-canonical sites. The leading U is less
    # constrained than the GCAUG core. These signals stay below exact sites.
    penalties = (0.5, 1.25, 1.25, 1.25, 1.0, 1.25)
    weight = np.zeros((6, 4), dtype=float)
    for j, (base, penalty) in enumerate(zip("UGCAUG", penalties)):
        weight[j, :] = -penalty
        weight[j, "ACGU".index(base)] = 0.0
    for pool, coefficient in (("max", 0.6), ("mean", 0.04)):
        filters.append(dict(weight=weight.copy(), bias=1.5, pool=pool,
                            start=0, end=96))
        coefficients.append(coefficient * 96 if pool == "mean"
                            else coefficient)

    # RBFOX can be recruited through its LASR complex, including the
    # G-rich/GU-rich recognition of hnRNP H/F and hnRNP M. These are weak
    # auxiliary clues, not substitutes for the direct GCAUG motif.
    exact("GUGUG", 0.35)
    exact("GUGUG", 0.08, pool="mean")
    exact("GGG", 0.20)
    exact("GGG", 0.025, pool="mean")

    # A degenerate GU-rich tract complements exact cofactor motifs:
    # hnRNP M/H sites need not be perfectly periodic or uninterrupted Gs.
    # The threshold excludes all-U tracts and typical mixed sequence.
    for pool, coefficient in (("max", 0.15), ("mean", 0.30)):
        filters.append(dict(
            weight=np.tile(np.array([-0.5, -0.5, 1.0, 0.5]), (12, 1)),
            bias=-8.0, pool=pool, start=0, end=90))
        coefficients.append(coefficient)

    # A weak G-over-C background signal reflects G-rich cofactor sites
    # and fewer local complementary Cs that could sequester those sites.
    filters.append(dict(weight=np.array([[0.5, 0.0, 1.0, 0.5]]),
                        bias=0.0, pool="mean", start=0, end=101))
    coefficients.append(1.0)

    # Motif-gated accessibility: only an exact core can activate. Reward
    # A/U-rich flanks within six bases on either side of a recognized site.
    for motif, coefficient in (("GCAUG", 0.6), ("UGCAUG", 0.4)):
        width = len(motif) + 12
        weight = np.tile(np.array([0.05, 0.0, 0.0, 0.10]), (width, 1))
        for j, base in enumerate(motif):
            weight[j + 6, :] = -2.0
            weight[j + 6, "ACGU".index(base)] = 0.0
        filters.append(dict(weight=weight, bias=0.0, pool="max",
                            start=0, end=102 - width))
        coefficients.append(coefficient)

    # Nearby direct and cofactor motifs provide a small cooperative bonus.
    # Both exact anchors must be present; the intervening RNA is ignored.
    for gap in range(17):
        for left, right in (("GCAUG", "GGG"), ("GGG", "GCAUG")):
            width = len(left) + gap + len(right)
            weight = np.zeros((width, 4), dtype=float)
            for offset, motif in ((0, left), (len(left) + gap, right)):
                for j, base in enumerate(motif):
                    weight[offset + j, "ACGU".index(base)] = 1.0
            filters.append(dict(weight=weight, bias=-7.0, pool="max",
                                start=0, end=102 - width))
            coefficients.append(0.1)

    return dict(filters=filters,
                V=np.array([np.zeros(len(filters)), coefficients]),
                b=np.array([0.0, -np.log(4.0) - 0.5]))
