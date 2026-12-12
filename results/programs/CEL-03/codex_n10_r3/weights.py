"""Hand-specified PBMC signatures; no learned parameters or external inputs."""

import numpy as np


def build(features, classes):
    """Build a deterministic, expression-capped immunological scoring model."""
    index = {gene: i for i, gene in enumerate(features)}
    labels = {label: i for i, label in enumerate(classes)}
    w = np.zeros((len(classes), len(features)), dtype=np.float32)
    b = np.zeros(len(classes), dtype=np.float32)

    def add(label, signature, scale=1.0):
        row = labels[label]
        for gene, value in signature.items():
            if gene in index:
                w[row, index[gene]] += scale * value

    b_signature = dict(MS4A1=1.4, CD79A=1.3, CD79B=1.0, CD19=0.7,
                       BANK1=0.7, CD74=0.35, CD22=0.5, VPREB3=0.5)
    mono_signature = dict(LYZ=0.65, S100A8=0.55, S100A9=0.55,
                          LST1=0.65, FCN1=0.65, CD14=0.8,
                          CTSS=0.35, TYROBP=0.5, VCAN=0.4)
    nk_signature = dict(GNLY=0.9, NKG7=0.8, KLRD1=1.0, PRF1=0.6,
                        GZMB=0.5, KLRF1=0.65, FCER1G=0.6, TYROBP=0.45)
    t_signature = dict(CD3D=1.0, CD3E=1.0, CD3G=0.55,
                       TRAC=0.65, TRBC2=0.4, BCL11B=0.4, CD5=0.25)
    cd4_signature = dict(CD4=0.65, CD40LG=0.35, IL7R=0.2,
                         CD8B=-0.7, CD8A=-0.35)
    naive_signature = dict(LEF1=1.0, TCF7=0.65, CCR7=0.4,
                           SELL=0.3, MAL=0.7, NOSIP=0.15, PIK3IP1=0.15)
    memory_signature = dict(S100A4=0.85, S100A6=0.15, ANXA1=0.45,
                            LGALS1=0.2, IL32=0.3, GZMK=0.5, CCL5=0.3)
    reg_signature = dict(FOXP3=4.0, IL2RA=1.8, CTLA4=0.8, IKZF2=1.2,
                         TIGIT=0.2, TNFRSF18=0.5, RTKN2=2.0,
                         LRRC32=0.5, CCR8=0.4, TNFRSF4=0.5, IKZF4=0.5,
                         IL7R=-1.0, CD40LG=-0.5)

    add('B_cell', b_signature)
    add('B_cell', t_signature, -0.25)
    b[labels['B_cell']] = -0.5
    add('CD14_monocyte', mono_signature)
    add('CD14_monocyte', t_signature, -0.3)
    b[labels['CD14_monocyte']] = -0.5
    add('NK_cell', nk_signature)
    add('NK_cell', t_signature, -0.65)
    b[labels['NK_cell']] = -0.5

    for label in ('CD4_memory_T', 'CD8_naive_T', 'CD4_naive_T', 'Treg'):
        add(label, t_signature)
        add(label, dict(LYZ=-0.25, S100A9=-0.2, CD79A=-0.35, MS4A1=-0.35))
    for label in ('CD4_memory_T', 'CD4_naive_T', 'Treg'):
        add(label, cd4_signature)

    add('CD4_memory_T', memory_signature, 0.55)
    add('CD4_memory_T', naive_signature, -0.45)
    b[labels['CD4_memory_T']] = 0.15
    add('CD4_naive_T', naive_signature, 0.55)
    add('CD4_naive_T', memory_signature, -0.45)
    b[labels['CD4_naive_T']] = -0.15
    add('CD8_naive_T', dict(CD8B=1.5, CD8A=1.0, CD4=-0.55,
                           CD40LG=-0.3, NKG7=0.3, CCL5=0.5, CST7=0.2))
    add('CD8_naive_T', naive_signature, 0.15)
    b[labels['CD8_naive_T']] = -0.5
    add('Treg', reg_signature)
    add('Treg', naive_signature, 0.35)
    add('Treg', memory_signature, 0.25)
    b[labels['Treg']] = -2.5

    # x - relu(x - cap) implements min(x, cap) on nonnegative RNA inputs.
    # Prioritize capping the subtype markers, whose detection is more useful
    # than unlimited abundance; leave weaker lineage contributions linear.
    cap_genes = list(dict.fromkeys(
        list(reg_signature) + list(naive_signature) + list(memory_signature)
        + list(cd4_signature) + list(t_signature) + list(b_signature)
        + list(nk_signature) + ['CD14', 'FCN1', 'LST1', 'CST7']))
    cap_genes = [g for g in cap_genes if g in index]
    hidden_w, hidden_b, hidden_out = [], [], []
    for gene in cap_genes:
        row = np.zeros(len(features), dtype=np.float32)
        row[index[gene]] = 1.0
        hidden_w.append(row)
        hidden_b.append(-3.0)
        hidden_out.append(-w[:, index[gene]].copy())

    # Ancillary activation markers alone should not establish Treg identity.
    row = np.zeros(len(features), dtype=np.float32)
    for gene in ('FOXP3', 'IL2RA', 'CTLA4', 'RTKN2'):
        if gene in index:
            row[index[gene]] = -1.0
    out = np.zeros(len(classes), dtype=np.float32)
    out[labels['Treg']] = -2.0
    hidden_w.append(row)
    hidden_b.append(1.0)
    hidden_out.append(out)
    assert 1 <= len(hidden_w) <= 64
    return dict(W0=w, b=b, W1=np.stack(hidden_w),
                b1=np.asarray(hidden_b, dtype=np.float32),
                W2=np.stack(hidden_out, axis=1))
