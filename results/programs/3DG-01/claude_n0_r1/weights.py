import numpy as np


def build(features, classes):
    """Hand-set loop-extrusion prior for CTCF site pairs (see FINAL.md).

    score = logit(called_loop) - logit(not_called); all weights live on the
    called_loop row, the not_called row is zero.
    """
    idx = {f: i for i, f in enumerate(features)}
    cls = {c: i for i, c in enumerate(classes)}
    pos = cls["called_loop"]
    n = len(features)

    w = np.zeros(n)
    # --- occupancy: both anchors must be strongly bound; the weaker one matters most
    w[idx["occupancy_min"]] = 1.0
    w[idx["occupancy_left"]] = 0.4
    w[idx["occupancy_right"]] = 0.4
    # --- motif strength (weaker site matters most)
    w[idx["motif_bits_min"]] = 0.06
    w[idx["motif_bits_left"]] = 0.02
    w[idx["motif_bits_right"]] = 0.02
    # --- orientation: convergent >> tandem >> divergent
    #     conv (+,-): 2*0.5 + 1.5 = +2.5 ; tandem: 0 ; divergent (-,+): -1.0 (-0.5 more below)
    w[idx["motif_orientation_left"]] = 0.5
    w[idx["motif_orientation_right"]] = -0.5
    w[idx["convergent_orientation"]] = 1.5
    # --- missing motif: orientation unknown (mixture of all orientations, ~+1.3 vs tandem)
    #     minus weaker/indirect binding (~-1); the lost bits are penalised via motif_bits
    w[idx["motif_absent_left"]] = 0.3
    w[idx["motif_absent_right"]] = 0.3
    # tied orientation flags: handled in the hidden layer
    b_pos = -14.0

    # --- hidden layer
    units = []  # (weights dict, bias, output weight)
    L = "log10_distance_bp"
    # distance profile: flat ~20-100 kb peak region, steep decline beyond ~100 kb
    units.append(({L: 1.0}, -5.0, -3.0))      # slope -3 beyond 100 kb
    units.append(({L: 1.0}, -5.5, -2.5))      # slope -5.5 beyond ~316 kb
    units.append(({L: -1.0}, 4.7, -1.0))      # mild loss very near the diagonal (<50 kb)
    # convergent pair with two strong motifs: orientation call is more reliable
    units.append(({"convergent_orientation": 10.0, "motif_bits_min": 1.0}, -22.0, 0.1))
    # divergent pair (left -, right +): extra penalty
    units.append(({"motif_orientation_left": -1.0, "motif_orientation_right": 1.0}, -1.0, -0.5))
    # convergent flag where a strand was tied: undo most of the convergent bonus
    units.append(({"convergent_orientation": 1.0, "motif_orientation_tied_left": 1.0,
                   "motif_orientation_tied_right": 1.0}, -1.0, -1.5))

    H = len(units)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((len(classes), H))
    for h, (ws, bias, out) in enumerate(units):
        for f, v in ws.items():
            W1[h, idx[f]] = v
        b1[h] = bias
        W2[pos, h] = out

    W0 = np.zeros((len(classes), n))
    W0[pos] = w
    b = np.zeros(len(classes))
    b[pos] = b_pos
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
