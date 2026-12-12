import numpy as np

# Prior: colorectal tumours bleed (the basis of faecal occult blood / FIT testing) and shed
# large numbers of epithelial cells into the lumen. Both add host-derived lipids to stool that
# are otherwise scarce there: plasma lipoprotein lipids (cholesteryl esters, PC, SM) and cell
# membrane lipids (PC, PE, ether/plasmalogen PC/PE, SM, ceramides). Arachidonate (20:4) and
# DHA-containing species are particularly characteristic of blood / host membranes rather than
# of diet or bacteria. Triacylglycerols and partial glycerides in stool mainly reflect diet and
# fat malabsorption, so they get no (or a small negative, contrastive) weight.

# Mode knobs (kept as constants; changed by hand between dev checks).
TG_WEIGHT = -0.5
BLOOD_BOOST = 2.0  # extra multiplier for the most blood-specific species
CAP = None         # cap (tried 1.5: dev AUROC 0.721 vs 0.729 linear -> kept linear) on each lipid-class mean z-score (None = purely linear model)


def _group_weight(name):
    n = name.strip()
    if n.startswith('CE('):
        w = 1.0 * BLOOD_BOOST
        if '20:4' in n or '22:6' in n or '18:2' in n:
            w = 1.3 * BLOOD_BOOST
        return w
    if n.startswith('PC(O-') or n.startswith('PC(P-') or n.startswith('PE(O-') or n.startswith('PE(P-'):
        return 1.0
    if n.startswith('PC(') or n.startswith('PE('):
        w = 1.0
        if '20:4' in n or '22:6' in n or '22:5' in n:
            w = 1.3 * BLOOD_BOOST
        return w
    if n.startswith('SM('):
        return 1.0
    if n.startswith('Cer(') or n.startswith('GlcCer('):
        return 0.7
    if n.startswith('Cholesterol sulfate'):
        return 0.0
    if n.startswith('TG(') or n.startswith('TG ('):
        return TG_WEIGHT
    if n.startswith('DG(') or n.startswith('DG ') or n.startswith('MG('):
        return TG_WEIGHT
    return 0.0


def build(features, classes):
    F = len(features)
    v = np.array([_group_weight(f) for f in features], dtype=float)
    pos = v > 0
    neg = v < 0
    w = np.zeros(F)
    if pos.any():
        w[pos] = v[pos] / v[pos].sum()
    if neg.any():
        w[neg] = -v[neg] / v[neg].sum() * abs(TG_WEIGHT)
    ci = {c: i for i, c in enumerate(classes)}
    W0 = np.zeros((2, F))
    W0[ci['crc']] = w * 2.0
    b = np.zeros(2)
    # features have median ~ -0.3; offset so the typical participant sits slightly negative
    b[ci['crc']] = 0.3
    if CAP is None:
        return {'W0': W0, 'b': b}

    # Hidden layer: one unit per lipid class. Each unit is relu(s_g - CAP), where s_g is the
    # weighted mean z-score of that class; subtracting it from the linear term turns that class's
    # contribution into A_g * min(s_g, CAP). That way one extreme class (e.g. a huge dietary-fat
    # load or a single very high phospholipid sample) cannot dominate the ranking alone.
    groups = np.array([_class_of(f) for f in features])
    names = [g for g in ['CE', 'PL', 'SM', 'CER', 'GLY'] if np.any((groups == g) & (w != 0))]
    H = len(names)
    W1 = np.zeros((H, F))
    b1 = np.full(H, -CAP)
    W2 = np.zeros((2, H))
    for h, g in enumerate(names):
        m = (groups == g) & (w != 0)
        A = 2.0 * w[m].sum()           # total (signed) linear weight of this class
        W1[h, m] = np.abs(w[m]) / np.abs(w[m]).sum()
        W2[ci['crc'], h] = -A
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}


def _class_of(name):
    n = name.strip()
    if n.startswith('CE('):
        return 'CE'
    if n.startswith('PC(') or n.startswith('PE('):
        return 'PL'
    if n.startswith('SM('):
        return 'SM'
    if n.startswith('Cer(') or n.startswith('GlcCer('):
        return 'CER'
    if n.startswith(('TG', 'DG', 'MG')):
        return 'GLY'
    return 'OTHER'
