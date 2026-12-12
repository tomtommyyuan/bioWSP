import numpy as np

# Hand-set rule-like model. Normal class has logit 0; each ectopic class gets a
# score built from clipped "evidence" ramps (hidden ReLU units) minus a threshold.


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cls = {c: i for i, c in enumerate(classes)}
    nF, nC = len(features), len(classes)
    N, S, V, F = (cls['normal'], cls['supraventricular_ectopic'],
                  cls['ventricular_ectopic'], cls['fusion'])

    rows, biases, outs = [], [], []

    def unit(feat, sign, knee, scale, out):
        """relu(sign*(x[feat]-knee)/scale); out maps class -> weight."""
        w = np.zeros(nF)
        w[idx[feat]] = sign / scale
        rows.append(w)
        biases.append(-sign * knee / scale)
        o = np.zeros(nC)
        for c, v in out.items():
            o[c] = v
        outs.append(o)

    # A ramp that rises from 0 at `knee` and saturates at `cap` units.
    def clipped(feat, sign, knee, scale, cap, out):
        unit(feat, sign, knee, scale, out)
        unit(feat, sign, knee + sign * cap * scale, scale,
             {c: -v for c, v in out.items()})

    # --- prematurity: rr_prev_ratio below 0.95, saturating at 0.65 ---
    clipped('rr_prev_ratio', -1, 0.95, 0.1, 3.0, {V: 0.35, S: 1.2})
    # strong prematurity argues against fusion (fusion beats are late-coupled)
    unit('rr_prev_ratio', -1, 0.85, 0.1, {F: -0.5})
    # late beat (escape): mild evidence for ventricular escape
    clipped('rr_prev_ratio', +1, 1.25, 0.1, 3.0, {V: 0.15})

    # --- following pause: compensatory pause after PVC; PAC resets sinus ---
    clipped('rr_next_ratio', +1, 1.05, 0.1, 3.0, {V: 0.35, S: 0.15})
    # short following interval: irregular rhythm (AF) rather than a PAC
    clipped('rr_next_ratio', -1, 0.95, 0.1, 3.0, {S: -0.8, V: -0.1})

    # --- morphology differs from the neighbours' median QRS ---
    clipped('qrs_corr_local', -1, 0.95, 0.1, 4.0, {V: 1.0, S: -1.2})
    # fusion bump: rises from corr 0.97, peaks at 0.85, back to 0 at ~0.73
    unit('qrs_corr_local', -1, 0.97, 0.04, {F: 0.5})
    unit('qrs_corr_local', -1, 0.85, 0.04, {F: -1.0})
    unit('qrs_corr_local', -1, 0.73, 0.04, {F: 0.5})   # floor at 0

    # --- widened QRS relative to neighbours ---
    clipped('qrs_width_ratio', +1, 1.1, 0.2, 4.0, {V: 1.0, S: -1.0})
    # fusion bump on width: rises from 1.0, peaks at 1.35, 0 at ~1.7
    unit('qrs_width_ratio', +1, 1.0, 0.1, {F: 0.5})
    unit('qrs_width_ratio', +1, 1.35, 0.1, {F: -1.0})
    unit('qrs_width_ratio', +1, 1.70, 0.1, {F: 0.5})
    # absolute width beyond 120 ms: mild ventricular evidence
    clipped('qrs_width_ms', +1, 115.0, 30.0, 2.0, {V: 0.3})

    # --- P-wave region unlike the neighbours' (ectopic or absent P) ---
    clipped('p_corr_local', -1, 0.7, 0.2, 4.0, {V: 0.25, S: 0.15, F: -0.3})

    W1 = np.array(rows)
    b1 = np.array(biases)
    W2 = np.array(outs).T

    W0 = np.zeros((nC, nF))
    b = np.zeros(nC)
    b[N] = 0.0
    b[S] = -2.2
    b[V] = -3.0
    b[F] = -2.0
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
