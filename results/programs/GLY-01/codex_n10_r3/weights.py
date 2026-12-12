"""Hand-specified serum N-glycan contrasts; no fitted parameters."""

import numpy as np


def glycan(h, n, f=0, s=0):
    name = f"Hex({h})HexNAc({n})"
    if f:
        name += f"dHex({f})"
    if s:
        name += f"NeuAc[+13.0316]({s})"
    return name


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    w = np.zeros(len(features), dtype=float)

    def add(h, n, f, s, value):
        w[idx[glycan(h, n, f, s)]] += value

    # Antennarity in both fucosylated and non-fucosylated glycans.
    for f in (0, 1):
        for tri_s, bi_s, positive, bisected, ordinary in (
            (3, 2, 0.35, 0.25, 0.10),
            (2, 1, 0.25, 0.15, 0.10),
            (1, 0, 0.10, 0.10, 0.00),
        ):
            add(6, 5, f, tri_s, positive)
            add(5, 5, f, bi_s, -bisected)
            add(5, 4, f, bi_s, -ordinary)
        for s, value in ((4, 0.10), (3, 0.075), (2, 0.025)):
            add(7, 6, f, s, value)
        add(5, 4, f, 2, -0.10)
        add(5, 4, f, 1, -0.10)
    add(6, 5, 2, 3, 0.10)

    # Greater terminal sialylation on liver-derived complex glycans.
    for f in (0, 1):
        for s, value in ((3, 0.20), (2, -0.10), (1, -0.10)):
            add(6, 5, f, s, value)
        for s, value in ((4, 0.10), (3, -0.05), (2, -0.05)):
            add(7, 6, f, s, value)
        add(5, 4, f, 2, 0.10)
        add(5, 4, f, 1, -0.10)

    # A smaller inflammatory immunoglobulin hypothesis: a shift from
    # fully galactosylated to agalactosylated neutral complex glycans.
    for f in (0, 1):
        for h, value in ((3, 0.10), (4, 0.05), (5, -0.15)):
            add(h, 4, f, 0, value)
        for h, value in ((3, 0.075), (4, 0.0375), (5, -0.1125)):
            add(h, 5, f, 0, value)

    w0 = np.zeros((len(classes), len(features)), dtype=float)
    b = np.zeros(len(classes), dtype=float)
    w0[classes.index("hcc")] = w / 2.0
    w0[classes.index("lc")] = -w / 2.0
    # Rounded log odds of the class counts supplied in TASK.md.
    b[classes.index("hcc")] = 0.5
    b[classes.index("lc")] = -0.5
    return {"W0": w0, "b": b}
