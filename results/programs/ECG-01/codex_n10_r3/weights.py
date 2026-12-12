import numpy as np


def build(features, classes):
    """Hand-set ECG rules expressed as a single bounded ReLU layer."""
    fi = {name: i for i, name in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    w0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    bias = np.zeros(len(classes), dtype=np.float64)
    rows, offsets, outputs = [], [], []
    s, v, f = ('supraventricular_ectopic', 'ventricular_ectopic', 'fusion')
    bias[ci[s]], bias[ci[v]], bias[ci[f]] = -0.85, -1.75, -2.45

    def ramp(coefficients, offset, scores):
        # clip(a.x + offset, 0, 1) = relu(z) - relu(z - 1).
        row = np.zeros(len(features), dtype=np.float64)
        out = np.zeros(len(classes), dtype=np.float64)
        for name, value in coefficients.items():
            row[fi[name]] = value
        for name, value in scores.items():
            out[ci[name]] = value
        rows.extend((row, row.copy()))
        offsets.extend((offset, offset - 1.0))
        outputs.extend((out, -out))

    # Prematurity and the following pause, relative to the local rhythm.
    ramp({'rr_prev_ratio': -4.0}, 3.8, {s: 3.2, v: 0.65, f: -0.65})
    ramp({'rr_next_ratio': 1 / 0.35}, -1.05 / 0.35,
         {s: -0.25, v: 0.45, f: -0.20})
    ramp({'rr_next_ratio': 2.0, 'rr_prev_ratio': -2.0}, -0.4, {s: 0.2})

    # Relative shape changes avoid treating stable bundle-branch block as PVC.
    ramp({'qrs_corr_local': -1 / 0.37}, 0.97 / 0.37,
         {s: -4.0, v: 2.35, f: 2.90})
    ramp({'qrs_corr_local': -1 / 0.9}, 0.65 / 0.9, {v: 1.20, f: -2.90})
    ramp({'qrs_corr_local': 1 / 0.035}, -0.96 / 0.035, {v: -1.5, f: -1.0})
    ramp({'qrs_width_ratio': 1 / 0.65}, -1.15 / 0.65,
         {s: -1.4, v: 1.15, f: 0.50})

    # Absolute width and area are supporting evidence, never sufficient alone.
    ramp({'r_halfwidth_ms': 1 / 23}, -32 / 23, {s: -1.2, v: 0.85, f: 0.40})
    ramp({'qrs_width_ms': 1 / 60}, -90 / 60, {v: 0.35})
    ramp({'qrs_area_abs_mvms': 1 / 60, 'qrs_ptp_mv': -45 / 60}, 0,
         {v: 0.35, f: 0.20})
    ramp({'r_halfwidth_ms': 1 / 25}, -60 / 25, {f: -0.80})

    # A changed preceding atrial waveform supports supraventricular ectopy.
    ramp({'p_corr_local': -1 / 0.9}, 0.85 / 0.9, {s: 1.20})
    # A small/absent P wave can also accompany junctional or atrial escape.
    # The slow-rhythm conjunction allows ectopy without a premature RR.
    ramp({'p_ptp_mv': -10.0}, 1.0, {s: 1.0})
    ramp({'rr_local_ms': 1 / 400, 'p_ptp_mv': -10.0}, -1.7, {s: 1.8})
    ramp({'rr_local_ms': 1 / 400, 'p_corr_local': -1 / 0.7}, -1.5, {s: 0.8})
    # Preserved atrial activation supports fusion when QRS shape is intermediate.
    ramp({'p_corr_local': 1 / 0.35}, -0.60 / 0.35, {f: 0.9})
    # Mild prematurity plus a changed P wave supports atrial ectopy only when
    # the QRS remains close to the local shape and width.
    ramp({'rr_prev_ratio': -4.0, 'p_corr_local': -0.6,
          'qrs_corr_local': 2.0, 'qrs_width_ratio': -1.0}, 3.5, {s: 2.0})
    return {'W0': w0, 'b': bias, 'W1': np.asarray(rows),
            'b1': np.asarray(offsets), 'W2': np.asarray(outputs).T}
