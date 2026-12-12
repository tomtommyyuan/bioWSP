import numpy as np

# probe: tent on line length rel + low spectral entropy (rhythmicity)
def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    W0 = np.zeros((2, n)); b = np.zeros(2)
    W0[1, idx["line_length_mean_rel_db"]] = 1.0
    W0[1, idx["entropy_mean"]] = -25.0
    b[1] = -6.0 + 25.0 * 0.70
    W1 = np.zeros((1, n)); b1 = np.zeros(1); W2 = np.zeros((2, 1))
    W1[0, idx["line_length_mean_rel_db"]] = 1.0
    b1[0] = -10.0
    W2[1, 0] = -2.0
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
