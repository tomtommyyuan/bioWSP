import numpy as np

# Linear score for "this cell comes from the BCR/FcR-XL-stimulated sample".
#
#   score = pS6 - 1.2 * pBtk - 1.2 * pNFkB
#
# * pS6 (ribosomal protein S6, end point of PI3K-Akt-mTOR and Erk-RSK) rises after
#   30 min of cross-linking, in B cells and also in other cells (e.g. Fc receptor
#   bearing myeloid cells); on its own it ranks cells with dev AUROC 0.64.
# * pBtk (anti-pBtk Y551 / pItk Y511) and pNFkB (p65 S529) are LOWER in the
#   cross-linked sample than in the reference across the cells (in this dataset
#   pBtk is a known down-regulated state marker in B cells at 30 min); subtracting
#   them raised dev AUROC to 0.72 and 0.76, and weighting them more strongly to
#   0.78.  They also partly cancel cell-type differences in baseline pS6.
# * Other BCR-cascade markers (pPlcg2, pErk, pp38, pAkt) respond mainly in the
#   minority of B cells, so adding them linearly over all PBMCs added cell-type
#   variance and did not help on dev; they are left out.
LINEAR = {'pS6': 1.0, 'pBtk': -1.2, 'pNFkB': -1.2}


def build(features, classes):
    idx = {m: i for i, m in enumerate(features)}
    pos = classes.index('BCR-XL')
    neg = classes.index('Reference')
    W0 = np.zeros((2, len(features)))
    b = np.zeros(2)
    for m, w in LINEAR.items():
        W0[pos, idx[m]] += w / 2
        W0[neg, idx[m]] -= w / 2
    return {'W0': W0, 'b': b}
