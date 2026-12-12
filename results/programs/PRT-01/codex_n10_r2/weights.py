import numpy as np


def build(features, classes):
    """Hand-specified acidic C18 retention model; no data access or fitting."""
    idx = {name: i for i, name in enumerate(features)}
    if len(classes) != 1:
        raise ValueError('This model predicts one retention-time target.')

    # Approximate acidic reversed-phase retention contributions, inspired by
    # residue-additive retention scales. C means carbamidomethyl cysteine.
    residue = dict(
        A=1.10, C=0.45, D=0.15, E=0.95, F=10.90, G=-0.35,
        H=-1.45, I=8.00, K=-2.05, L=9.30, M=6.20, N=-0.85,
        P=2.10, Q=-0.40, R=-1.40, S=-0.15, T=0.65, V=5.00,
        W=12.25, Y=4.85,
    )
    # Effective contributions at either terminus replace the interior value.
    # The protonated N terminus particularly attenuates aliphatic retention.
    n_terminal = dict(
        A=0.35, C=0.20, D=0.50, E=1.00, F=7.50, G=0.20,
        H=-0.10, I=4.40, K=-0.60, L=5.55, M=4.40, N=0.20,
        P=2.10, Q=-0.70, R=0.50, S=0.80, T=0.80, V=2.90,
        W=11.10, Y=3.70,
    )
    c_terminal = dict(
        A=-0.30, C=0.00, D=-0.50, E=0.00, F=10.30, G=-0.70,
        H=-1.70, I=8.20, K=-1.45, L=9.30, M=5.80, N=-1.10,
        P=2.10, Q=-1.10, R=-1.10, S=-1.20, T=0.00, V=4.80,
        W=12.10, Y=4.40,
    )
    score = np.zeros(len(features), dtype=np.float64)
    for aa, value in residue.items():
        score[idx['n_' + aa]] = value
        score[idx['nterm_' + aa]] = n_terminal[aa] - value
        score[idx['cterm_' + aa]] = c_terminal[aa] - value

    # Formate is a weak ion-pairing counterion: protonated guanidine and
    # imidazole groups therefore receive extra aqueous-solvation penalties.
    score[idx['n_R']] -= 1.50
    score[idx['n_H']] -= 1.50

    # A continuous concave mapping models diminishing retention increments
    # at higher organic solvent concentrations. Its units are gradient minutes.
    scale = 1.10
    hidden, biases, output = [], [], []

    def hinge(vector, offset, coefficient):
        hidden.append(vector.copy())
        biases.append(offset)
        output.append(coefficient)

    for threshold, decrement in ((18.0, 0.30), (30.0, 0.12), (45.0, 0.08)):
        hinge(score, -threshold, -scale * decrement)
    # Weakly retained peptides approach the loading/void-time regime, while
    # the most hydrophobic peptides approach the end of the solvent gradient.
    hinge(-score, 3.0, scale)
    hinge(score, -75.0, -scale * 0.30)

    length = np.zeros(len(features), dtype=np.float64)
    length[idx['length']] = 1.0
    hinge(length, -15.0, -0.60)
    hinge(-length, 9.0, -1.10)

    basic = np.zeros(len(features), dtype=np.float64)
    basic[idx['n_basic']] = 1.0
    hinge(basic, -1.0, -1.20)

    return dict(
        W0=(scale * score)[None, :],
        b=np.array([7.0], dtype=np.float64),
        W1=np.stack(hidden),
        b1=np.array(biases, dtype=np.float64),
        W2=np.array([output], dtype=np.float64),
    )
