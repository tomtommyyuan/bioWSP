"""Hand-written RBFOX2 sequence-recognition model; no learned parameters."""

import numpy as np


def build(features, classes):
    filters = []
    coefficients = []
    alphabet = "ACGU"

    def exact(motif, coefficient, pool="max", start=0, end=None):
        width = len(motif)
        if end is None:
            end = 102 - width
        weight = np.zeros((width, 4), dtype=float)
        for position, base in enumerate(motif):
            weight[position, alphabet.index(base)] = 1.0
        filters.append(dict(weight=weight, bias=1.0 - width,
                            pool=pool, start=start, end=end))
        coefficients.append(coefficient)

    # A complete GCAUG core is the principal evidence of direct binding.
    exact("GCAUG", 3.0)
    exact("UGCAUG", 1.6)

    # Broad nested intervals approximate a gentle preference for the peak.
    # Intervals refer to the central nucleotide of the recognition sequence.
    for radius, core_bonus, full_bonus in ((35, 0.35, 0.20),
                                           (20, 0.45, 0.25),
                                           (10, 0.25, 0.15)):
        exact("GCAUG", core_bonus, start=50 - radius - 2,
              end=51 + radius - 2)
        exact("UGCAUG", full_bonus, start=50 - radius - 3,
              end=51 + radius - 3)

    # Multiple recognition sites increase the chance of occupancy. Scale
    # mean pooling by its number of starts to obtain an exact motif count.
    exact("GCAUG", 0.45 * 97, pool="mean")
    exact("UGCAUG", 0.25 * 96, pool="mean")

    # Lower-affinity recognition sequences retain the most constrained core
    # positions. Their contributions are deliberately below a canonical site.
    for motif, coefficient in (("GCUUG", 0.65), ("GCACG", 0.65),
                               ("GAAUG", 0.40), ("GCCUG", 0.25),
                               ("GCGUG", 0.25), ("GCAUA", 0.20)):
        exact(motif, coefficient)
        exact("U" + motif, coefficient * 0.5)
        exact(motif, coefficient * 0.25, start=23, end=74)

    # Very weak terminal-G substitutions and a small preference for a U
    # immediately after the canonical site broaden the affinity hierarchy.
    for motif in ("GCAUC", "GCAUU"):
        exact(motif, 0.25)
        exact("U" + motif, 0.125)
    exact("GCAUGU", 0.40)
    exact("UGCAUGU", 0.20)

    # A weak preference for U-rich RNA reflects accessible intronic binding
    # contexts. This is sequence evidence, not a transcript-region label.
    for start, end, coefficient in ((0, 101, 1.0), (25, 76, 1.0)):
        filters.append(dict(weight=np.array([[0.25, 0.0, 0.35, 1.0]]),
                            bias=0.0, pool="mean", start=start, end=end))
        coefficients.append(coefficient)

    # RBFOX2 participates in the LASR ribonucleoprotein assembly. GU-rich,
    # G-rich and poly-U elements can mark recruitment by its hnRNP partners;
    # they remain weaker evidence than a direct RBFOX recognition site.
    for motif, coefficient in (("GUGUG", 0.65), ("UGUGU", 0.45),
                               ("GGGG", 0.45), ("UUUUU", 0.25),
                               ("GGUGG", 0.40), ("UGGUG", 0.40),
                               ("GUUGU", 0.30), ("UGUUG", 0.30)):
        exact(motif, coefficient)
        exact(motif, coefficient * 0.5, start=25, end=72)
        exact(motif, coefficient * 0.15 * (102 - len(motif)), pool="mean")

    # Partner recognition can tolerate interruptions in a GU-rich tract.
    # These detectors activate only above 75% G/U, at two length scales.
    for width in (8, 16):
        weight = np.tile(np.array([0.0, 0.0, 1.0, 1.0]), (width, 1))
        for pool in ("max", "mean"):
            filters.append(dict(weight=weight.copy(), bias=-0.75 * width,
                                pool=pool, start=0, end=102 - width))
            coefficients.append(2.0 / width)

    return dict(filters=filters,
                V=np.array([np.zeros(len(filters)), coefficients]),
                b=np.array([0.0, -3.5]))
