import re
import numpy as np

# Linear model, score = sum_i w_i * x_i + BIAS, with w_i set by composition rules (prior knowledge, not fitted).
# Two axes: a "tumour" axis (branching + outer-arm fucosylation, up in HCC) and a "liver-disease severity" axis
# (IgG-type agalactosylated / bisected glycans up, hepatocyte-type sialylated biantennary down in advanced
# cirrhosis), oriented so that less-advanced background disease points towards HCC.
# Groups set to 0.0 were considered and left out (no clear prior / no gain on dev).
GROUP_W = {
    "branched": 0.5,        # tri-/tetra-antennary galactosylated complex glycans (GnT-V / GnT-IV up in HCC)
    "branched_fuc": 0.5,   # extra per fucose on branched glycans (outer-arm / sLeX fucose up in HCC)
    "bi_multifuc": 0.6,     # biantennary with 2 fucoses (antennary + core fucose)
    "bi_corefuc": 0.0,      # biantennary galactosylated, mono-fucosylated (core fucose up in HCC)
    "agalacto_fuc": 0.0,   # agalactosylated / bisected fucosylated (IgG-type, fibrosis/cirrhosis marker)
    "agalacto": 0.0,       # agalactosylated non-fucosylated
    "oligomannose": 0.0,   # high-mannose glycans reported raised in HCC serum
    "a2": 0.0,             # dominant disialylated biantennary (transferrin / A1AT), relatively diluted
}


SEVERITY_SCALE = 2.0
BIAS = 12.0  # shifts the decision threshold only; does not change ranking / AUROC


def parse(name):
    c = {"Hex": 0, "HexNAc": 0, "dHex": 0, "NeuAc": 0}
    for m in re.finditer(r"(HexNAc|dHex|Hex|NeuAc)(?:\[[^\]]*\])?\((\d+)\)", name):
        c[m.group(1)] = int(m.group(2))
    return c["Hex"], c["HexNAc"], c["dHex"], c["NeuAc"]


def severity_weight(name):
    """Liver-disease severity axis: + for hepatocyte-type sialylated biantennary, - for IgG-type
    agalactosylated / bisected glycans (which rise as cirrhosis advances)."""
    H, N, F, S = parse(name)
    if H == 5 and N == 4 and S >= 1 and F == 0:
        return 0.5
    if S == 0 and N >= 4 and H <= 5 and H - 3 < N - 2:
        return -0.5 if F else -0.25
    if N >= 5 and H <= 5:  # bisected, sialylated
        return -0.25
    return 0.0


def feature_weight(name, g=GROUP_W):
    return tumour_weight(name, g) + SEVERITY_SCALE * severity_weight(name)


def tumour_weight(name, g=GROUP_W):
    H, N, F, S = parse(name)
    w = 0.0
    if N == 2:
        return g["oligomannose"]
    gal = H - 3  # galactoses (for complex types)
    if N >= 5 and H >= 6:
        # branched (tri-/tetra-antennary) galactosylated
        w += g["branched"] + g["branched_fuc"] * F
    elif H == 5 and N == 4:
        if F >= 2:
            w += g["bi_multifuc"]
        elif F == 1 and S >= 1:
            w += g["bi_corefuc"]
        elif F == 0 and S == 2:
            w += g["a2"]
    elif N >= 4 and gal < N - 2 and S == 0:
        # under-galactosylated (agalacto / bisected / monogalacto) neutral complex
        w += g["agalacto_fuc"] if F >= 1 else g["agalacto"]
    return w


def build(features, classes):
    w = np.array([feature_weight(f) for f in features], dtype=float)
    W0 = np.zeros((2, len(features)))
    i1 = classes.index("hcc")
    i0 = classes.index("lc")
    W0[i1] = w / 2.0
    W0[i0] = -w / 2.0
    b = np.zeros(2)
    b[i1] = BIAS / 2.0
    b[i0] = -BIAS / 2.0
    return {"W0": W0, "b": b}
