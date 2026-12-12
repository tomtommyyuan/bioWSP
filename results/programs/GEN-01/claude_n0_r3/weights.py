import numpy as np


def build(features, classes):
    """Hand-set linear model (plus a few hinge units) scoring haploinsufficiency
    from adult tissue expression.  No fitting: every number is a prior.

    score = logit[1] - logit[0]; we put the whole score on logit[1] and keep
    logit[0] at zero.
    """
    n = len(features)
    idx = {f: i for i, f in enumerate(features)}
    ci = {c: i for i, c in enumerate(classes)}
    pos = ci["haploinsufficient"]
    neg = ci["dosage_sensitivity_unlikely"]

    def find(sub):
        return [i for f, i in idx.items() if sub in f]

    brain = find("_brain_")
    blood = find("whole_blood") + find("ebv_transformed") + find("spleen")
    liver = find("liver")
    testis = find("testis")
    pancreas = find("pancreas")
    stomach = find("stomach")
    muscle = find("muscle_skeletal")
    fibro = find("cultured_fibroblasts")
    pituitary = find("pituitary")
    nerve = find("nerve_tibial")

    def group(ids):
        v = np.zeros(n)
        v[ids] = 1.0 / len(ids)
        return v

    mean_all = np.full(n, 1.0 / n)

    # Linear part (in the "score" direction).
    w = np.zeros(n)
    # Broad, robust expression: haploinsufficient genes are typically
    # regulators/broadly used; LoF-tolerant genes are often low/restricted.
    w += 0.8 * mean_all
    # Brain enrichment: neurodevelopmental genes dominate HI curation.
    w += 0.9 * (group(brain) - mean_all)
    # Developmental/mesenchymal regulators, pituitary/nerve TF-rich tissues.
    w += 0.15 * (group(fibro) - mean_all)
    w += 0.10 * (group(pituitary) - mean_all)
    w += 0.05 * (group(nerve) - mean_all)
    # Tissue-restricted programmes typical of LoF-tolerant genes:
    # immune/blood, liver metabolism, testis, digestive enzymes, muscle.
    w -= 0.45 * (group(blood) - mean_all)
    w -= 0.30 * (group(liver) - mean_all)
    w -= 0.35 * (group(testis) - mean_all)
    w -= 0.15 * (group(pancreas) - mean_all)
    w -= 0.10 * (group(stomach) - mean_all)
    w -= 0.05 * (group(muscle) - mean_all)

    W0 = np.zeros((2, n))
    W0[pos] = w
    b = np.zeros(2)
    b[pos] = 1.5  # ~93% positives: default to haploinsufficient

    # Hinge units: penalise strong tissue-specific spikes beyond the gene's
    # own average (restricted expression), which linear terms only partly catch.
    units = []
    for ids, wt in [(blood, 0.6), (liver, 0.5), (testis, 0.5), (pancreas, 0.3)]:
        units.append((group(ids) - mean_all, -0.8, -wt))
    # Very low expression everywhere (pseudogene-like / unexpressed) -> penalise.
    units.append((-mean_all, -1.0, -0.6))
    H = len(units)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (vec, bias, out) in enumerate(units):
        W1[h] = vec
        b1[h] = bias
        W2[pos, h] = out
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
