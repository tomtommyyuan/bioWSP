import numpy as np

# Hand-set linear model. Rationale: colorectal tumours bleed and shed cells into the lumen far more
# than controls or adenomas. Faecal content of host/plasma-type lipids therefore rises in CRC:
# cholesteryl esters (almost exclusively lipoprotein-derived; dietary CE is hydrolysed in the small
# intestine), phosphatidylcholines / sphingomyelins (lipoprotein surface + cell membranes, PUFA-rich
# species like 18:2/20:4/22:6 being typical of plasma and erythrocytes), ether/plasmalogen
# phospholipids (erythrocyte and cell membranes) and ceramides / glucosylceramides (shed cells).
# Triglycerides, DG and MG are mostly dietary / bacterial-lipolysis products and get little weight.

GROUP_W = {
    'CE': 1.5,
    'PC': 0.6,
    'PC_PUFA': 0.8,
    'SM': 0.6,
    'ETHER': 0.5,
    'PE': 0.4,
    'CER': 0.3,
    'GLCCER': 0.3,
    'TG': -0.4,
    'DG': -0.3,
    'MG': 0.0,
    'CS': 0.0,
}


def group_of(name):
    n = name.strip()
    if n.startswith('CE('):
        return 'CE'
    if n.startswith('Cholesterol sulfate'):
        return 'CS'
    if n.startswith('GlcCer'):
        return 'GLCCER'
    if n.startswith('Cer('):
        return 'CER'
    if n.startswith('SM('):
        return 'SM'
    if n.startswith('PC(O-') or n.startswith('PC(P-') or n.startswith('PE(O-') or n.startswith('PE(P-'):
        return 'ETHER'
    if n.startswith('PC('):
        if any(t in n for t in ('20:4', '20:5', '22:5', '22:6', '18:2')):
            return 'PC_PUFA'
        return 'PC'
    if n.startswith('PE('):
        return 'PE'
    if n.startswith('DG'):
        return 'DG'
    if n.startswith('MG'):
        return 'MG'
    if n.startswith('TG'):
        return 'TG'
    return None


def build(features, classes):
    F = len(features)
    pos = classes.index('crc')
    groups = [group_of(f) for f in features]
    counts = {}
    for g in groups:
        counts[g] = counts.get(g, 0) + 1
    w = np.zeros(F)
    for i, g in enumerate(groups):
        if g is None:
            continue
        # each group contributes by its weight, spread over its members (sqrt to not over-penalise big groups)
        w[i] = GROUP_W[g] / np.sqrt(counts[g])
    W0 = np.zeros((2, F))
    W0[pos] = w
    b = np.zeros(2)
    if CLIP is None:
        return {'W0': W0, 'b': b}
    # Saturation: each class mean m_g (mean of its standardized members) is capped at CLIP, so a few
    # extreme samples cannot dominate the ranking. contribution = c_g * min(m_g, CLIP)
    #   = c_g * m_g - c_g * relu(m_g - CLIP); the linear part is already in W0.
    used = [g for g in GROUP_W if GROUP_W[g] != 0 and g in counts]
    H = len(used)
    W1 = np.zeros((H, F))
    b1 = np.full(H, -CLIP)
    W2 = np.zeros((2, H))
    for h, g in enumerate(used):
        members = [i for i, gg in enumerate(groups) if gg == g]
        W1[h, members] = 1.0 / len(members)
        c_g = GROUP_W[g] * np.sqrt(counts[g])  # so that c_g * m_g == sum_i w_i x_i
        W2[pos, h] = -c_g
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}


CLIP = 1.5
