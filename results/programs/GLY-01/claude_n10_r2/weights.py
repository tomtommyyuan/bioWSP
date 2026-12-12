"""Hand-set linear model: HCC vs liver cirrhosis from the serum N-glycome.

Each glycan composition is parsed into (Hex, HexNAc, dHex, NeuAc) counts, assigned a
structural class by rule, and that class gets a hand-chosen weight. The model is a
"liver-disease severity" axis on which HCC patients (often compensated liver disease)
sit on the healthier side than the cirrhosis-only patients:

* towards HCC: non-fucosylated, fully galactosylated, sialylated bi-/tri-/tetra-antennary
  glycans - the main glycans of liver-made serum proteins (transferrin, alpha1-antitrypsin,
  haptoglobin, ...), which lose share as liver synthetic function fails.
* towards cirrhosis: (a) fucosylation of these sialylated glycans (core and antennary
  fucosylation rise steeply in cirrhosis - fucosylated haptoglobin, GlycoCirrhoTest-type
  changes), (b) glycans with two fucoses, (c) agalactosylated / bisected (IgG/IgA-type)
  glycans such as NGA2FB, which increase with the hypergammaglobulinemia of cirrhosis.
Oligomannose, truncated and hybrid glycans get weight 0.
"""
import re
import numpy as np

Q = dict(
    sia_nofuc=1.0,       # non-fucosylated sialylated complete bi/tri/tetra-antennary
    sia_fuc_bi=-0.5,     # (core-)fucosylated sialylated biantennary
    sia_fuc_multi=-0.4,  # fucosylated sialylated tri/tetra-antennary
    difuc=-0.5,          # dHex >= 2 (antennary + core fucose)
    agal=-0.3,           # neutral agalacto / monogalacto / bisected
    bisect_sia=-0.2,     # bisected or under-galactosylated sialylated
)
SCALE = 0.25
BIAS = 1.5  # prior shift towards HCC (about 3 in 4 patients have HCC); does not affect AUROC


def parse(name):
    def g(tag):
        m = re.search(tag + r"\((\d+)\)", name)
        return int(m.group(1)) if m else 0
    H = g(r"(?<![a-zA-Z])Hex")
    N = g("HexNAc")
    F = g("dHex")
    S = g(r"NeuAc\[\+13\.0316\]")
    return H, N, F, S


def severity_weight(name, q=Q):
    H, N, F, S = parse(name)
    if N <= 3:
        return 0.0  # oligomannose, truncated, hybrid
    complete = H >= N + 1  # fully galactosylated bi (N=4,H=5), tri (N=5,H=6), tetra (N=6,H=7)
    if F >= 2:
        return q["difuc"]
    if complete and S >= 1:
        if F == 0:
            return q["sia_nofuc"]
        return q["sia_fuc_bi"] if N == 4 else q["sia_fuc_multi"]
    if complete:
        return 0.0  # neutral fully galactosylated (G2, G2F, asialo tri)
    if S == 0:
        return q["agal"]
    return q["bisect_sia"]


def build(features, classes):
    w = SCALE * np.array([severity_weight(f) for f in features], dtype=float)
    ci = {c: i for i, c in enumerate(classes)}
    W0 = np.zeros((2, len(features)))
    W0[ci["hcc"]] = w / 2
    W0[ci["lc"]] = -w / 2
    b = np.zeros(2)
    b[ci["hcc"]] = BIAS / 2
    b[ci["lc"]] = -BIAS / 2
    return {"W0": W0, "b": b}
