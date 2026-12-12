import math
import numpy as np

# ---------------------------------------------------------------------------
# Hand-set retention model (no fitting).
#
# 1. A Krokhin/SSRCalc-style hydrophobicity H = sum of per-residue retention
#    coefficients (units ~ %ACN on the classic TFA scale), with basic residues
#    made more negative for a formic-acid (weak ion-pairing) mobile phase, and a
#    reduced contribution of a hydrophobic N-terminal residue (next to the free
#    alpha-amine).
# 2. SSRCalc-like non-linear corrections via ReLU units: short-peptide and
#    long-peptide length penalties and compression of very hydrophobic H (H>38).
# 3. A linear conversion H -> minutes on this 4-35 % ACN / 50 min gradient
#    (0.62 %ACN/min, ~0.66 min per H unit, see FINAL.md), with the intercept
#    chosen so the expected prediction for a typical tryptic peptide equals the
#    stated training mean (33.9 min), and a compression unit for peptides that
#    would elute after the gradient ends (~50 min, wash ramp).
# ---------------------------------------------------------------------------

# retention coefficients (H units)
RC = dict(W=11.0, F=10.5, L=9.6, I=8.4, M=5.8, V=5.0, Y=4.5, C=0.5, P=0.3, A=0.8,
          E=0.0, T=0.4, D=-0.5, Q=-0.9, S=-0.8, G=-0.9, N=-1.2,
          R=-2.4, H=-2.5, K=-3.2)

# approximate residue frequencies of the human proteome (%)
FREQ = dict(L=9.96, S=8.33, E=7.10, A=7.02, G=6.57, P=6.31, V=5.96, K=5.72, R=5.64,
            T=5.36, D=4.74, Q=4.77, I=4.33, F=3.65, N=3.59, Y=2.66, H=2.63, C=2.30,
            M=2.13, W=1.22)

MIN_PER_H = 0.66         # minutes per H unit
TARGET_MEAN = 33.9        # stated mean of the target (TASK.md)
MEAN_LEN, SD_LEN = 14.3, 5.0   # typical tryptic-peptide length distribution
MISSED_KR = 0.15          # mean number of internal K/R (missed cleavages)


def nterm_corr(a):
    """Change of H when residue a is at the N-terminus."""
    r = RC[a]
    if r > 0:
        return -0.4 * r            # hydrophobic side chain next to NH3+ counts less
    if a in 'KRH':
        return 0.3 * -r            # extra charge adjacent to the N-terminal charge costs less
    return 0.0


def _erelu(mu, sd, c):
    """E[relu(X - c)] for X ~ N(mu, sd^2)."""
    z = (mu - c) / sd
    phi = math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    Phi = 0.5 * (1 + math.erf(z / math.sqrt(2)))
    return sd * phi + (mu - c) * Phi


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    D = len(features)
    aas = list(RC)

    # ---- hydrophobicity H as a linear function of x --------------------------
    wH = np.zeros(D)
    for a in aas:
        wH[idx['n_' + a]] += RC[a]
        wH[idx['nterm_' + a]] += nterm_corr(a)

    # ---- expected moments of H for a typical tryptic peptide (rule-based) ----
    inner = {a: f for a, f in FREQ.items() if a not in 'KR'}
    tot = sum(inner.values())
    p = {a: f / tot for a, f in inner.items()}
    m1 = sum(p[a] * RC[a] for a in p)
    v1 = sum(p[a] * RC[a] ** 2 for a in p) - m1 ** 2
    n_in = MEAN_LEN - 1 - MISSED_KR
    m_nt = sum(p[a] * nterm_corr(a) for a in p)
    EH = (n_in * m1 + 0.5 * (RC['K'] + RC['R']) * (1 + MISSED_KR) + m_nt)
    SDH = math.sqrt(n_in * v1 + SD_LEN ** 2 * m1 ** 2)

    # ---- hidden ReLU units ---------------------------------------------------
    W1, b1, W2 = [], [], []
    L = np.zeros(D); L[idx['length']] = 1.0

    # (a) compression of very hydrophobic peptides: H' = H - 0.3 (H - 38)
    W1.append(wH.copy()); b1.append(-38.0); W2.append(-0.3 * MIN_PER_H)
    corr_mean = -0.3 * _erelu(EH, SDH, 38.0)
    # (b) short peptides (<10 residues) retain less: ~ -0.027 H per missing residue
    H_short = 15.0
    W1.append(-L); b1.append(10.0); W2.append(-0.027 * H_short * MIN_PER_H)
    corr_mean += -0.027 * H_short * _erelu(-MEAN_LEN, SD_LEN, -10.0)
    # (c) long peptides (>20 residues): ~ -0.01 H per extra residue
    H_long = 45.0
    W1.append(L.copy()); b1.append(-20.0); W2.append(-0.01 * H_long * MIN_PER_H)
    corr_mean += -0.01 * H_long * _erelu(MEAN_LEN, SD_LEN, 20.0)

    # linear part in minutes
    b0 = TARGET_MEAN - MIN_PER_H * (EH + corr_mean)
    W0 = MIN_PER_H * wH

    # (d) gradient end: elution after ~50 min happens in the steep wash ramp
    W1.append(W0.copy()); b1.append(b0 - 50.0); W2.append(-0.5)
    # (e) very hydrophilic peptides bunch up near the start (loading at 4 % ACN)
    W1.append(-W0.copy()); b1.append(12.0 - b0); W2.append(0.4)

    return {
        'W0': W0.reshape(1, D).astype(np.float64),
        'b': np.array([b0], dtype=np.float64),
        'W1': np.array(W1, dtype=np.float64),
        'b1': np.array(b1, dtype=np.float64),
        'W2': np.array(W2, dtype=np.float64).reshape(1, -1),
    }
