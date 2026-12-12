import numpy as np

# Hand-set log-odds model for NICU admission from antepartum maternal variables.
# Inputs are z-scores (training-year mean/sd). Approximate scales inferred from the
# percentile table in TASK.md:
#   MAGER: mean ~29.5 y, sd ~5.8 y      (z=+0.95 ~ 35 y, z=+1.8 ~ 40 y, z=-1.6 ~ 20 y)
#   BMI:   mean ~27.8,   sd ~6.9        (z=+1.0 ~ 35, z=+1.8 ~ 40, z=-1.35 ~ 18.5)
#   PRIORLIVE: 1 birth ~ 0.75 z, 0 births ~ -0.85 z
#   PRIORDEAD: 1 prior fetal death ~ 5.9 z
#   PRIORTERM: 1 prior termination ~ 1.2 z
#   RF_PDIAB: indicator 0 -> -0.11, 1 -> +9.37  (1 unit = 9.48 z)
#   RF_PHYPE: indicator 0 -> -0.17, 1 -> +5.80  (1 unit = 5.97 z)
#
# Literature-level effects (log odds ratios) used:
#   pre-gestational diabetes ~ OR 3.5  -> 1.25 per indicator
#   chronic hypertension     ~ OR 2.2  -> 0.80 per indicator
#   prior fetal death        ~ OR 1.6 per event
#   prior other terminations ~ OR 1.1 per event
#   nulliparity              ~ OR 1.2 vs para 1; grand multiparity mildly raised
#   maternal age U-shape: teens mildly raised, >=35 rising, >=40 ~ OR 1.4
#   BMI: obesity raises risk roughly monotonically; underweight mildly raised


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    D = len(features)
    pos = classes.index('nicu')
    neg = 1 - pos

    w_lin = np.zeros(D)
    w_lin[idx['RF_PDIAB']] = 1.25 / 9.48
    w_lin[idx['RF_PHYPE']] = 0.80 / 5.97
    w_lin[idx['PRIORDEAD']] = 0.47 / 5.9
    w_lin[idx['PRIORTERM']] = 0.10 / 1.2
    w_lin[idx['missing__BMI']] = 0.10

    # hidden hinge units: (feature, direction, knot, weight on nicu logit)
    hinges = [
        ('MAGER', -1.0, -1.0, 0.15),   # young mothers (< ~23.5 y), steeper below
        ('MAGER', +1.0, 0.6, 0.25),    # advanced maternal age (> ~33 y)
        ('BMI', +1.0, -0.3, 0.15),   # overweight/obesity (> ~25.7)
        ('BMI', +1.0, 1.0, 0.05),      # extra for class II/III obesity
        ('BMI', -1.0, -1.2, 0.30),     # underweight (< ~19.5)
        ('PRIORLIVE', -1.0, -0.5, 0.60),  # nulliparous
        ('PRIORLIVE', +1.0, 1.4, 0.15),   # grand multiparity (> ~3 prior births)
    ]
    H = len(hinges)
    W1 = np.zeros((H, D))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (f, s, knot, w) in enumerate(hinges):
        # relu(s * (x - knot))
        W1[h, idx[f]] = s
        b1[h] = -s * knot
        W2[pos, h] = w

    W0 = np.zeros((2, D))
    W0[pos] = w_lin
    b = np.zeros(2)
    b[pos] = -2.3
    del neg
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
