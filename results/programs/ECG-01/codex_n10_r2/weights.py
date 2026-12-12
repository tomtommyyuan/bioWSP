"""Hand-written timing and morphology rules; no learned parameters."""

import numpy as np


def build(features, classes):
    fi = {name: i for i, name in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    n = len(features)
    k = len(classes)
    W0 = np.zeros((k, n), dtype=float)
    b = np.zeros(k, dtype=float)
    rows, offsets, outputs = [], [], []

    def hinge(terms, offset, **scores):
        row = np.zeros(n, dtype=float)
        for name, value in terms.items():
            row[fi[name]] = value
        out = np.zeros(k, dtype=float)
        for name, value in scores.items():
            out[ci[name]] = value
        rows.append(row)
        offsets.append(offset)
        outputs.append(out)

    def capped(terms, offset, cap, **scores):
        hinge(terms, offset, **scores)
        hinge(terms, offset - cap, **{name: -v for name, v in scores.items()})

    b[ci["supraventricular_ectopic"]] = -0.75
    b[ci["ventricular_ectopic"]] = -2.5
    b[ci["fusion"]] = -1.6

    # Early arrival and a longer interval afterwards support an ectopic origin.
    capped({"rr_prev_ratio": -1}, 0.98, 0.40,
           supraventricular_ectopic=8.0, ventricular_ectopic=2.0, fusion=-2.0)
    capped({"rr_next_ratio": 1, "rr_prev_ratio": -1}, -0.15, 1.20,
           supraventricular_ectopic=2.5, ventricular_ectopic=0.8)
    capped({"rr_prev_ratio": 1, "rr_next_ratio": 1}, -2.05, 0.60,
           ventricular_ectopic=0.5)

    # Changed atrial activation can identify ectopy without marked prematurity.
    capped({"p_corr_local": -1}, 0.9, 1.3, supraventricular_ectopic=1.8)
    capped({"p_ptp_mv": -1}, 0.12, 0.12, supraventricular_ectopic=10.0)
    # Weak preceding atrial activity combined with a slow rhythm can indicate
    # a junctional escape beat; strong P activity offsets this evidence.
    capped({"rr_prev_ms": 0.001, "p_ptp_mv": -5.0}, -0.70, 0.80,
           supraventricular_ectopic=2.5)
    capped({"rr_prev_ratio": 1, "p_ptp_mv": -2.0}, -0.95, 0.80,
           supraventricular_ectopic=2.5)
    capped({"qrs_corr_local": -1}, 0.94, 1.2, supraventricular_ectopic=-7.0)
    capped({"qrs_width_ratio": 1}, -1.25, 1.0, supraventricular_ectopic=-1.4)
    capped({"r_halfwidth_ms": 1}, -45.0, 45.0, supraventricular_ectopic=-0.025)

    # Ventricular activation usually changes the local QRS and broadens it.
    capped({"qrs_corr_local": -1}, 0.96, 1.2, ventricular_ectopic=4.5)
    capped({"qrs_width_ratio": 1}, -1.15, 1.0, ventricular_ectopic=1.6)
    capped({"r_halfwidth_ms": 1}, -35.0, 50.0, ventricular_ectopic=0.045)
    # Total duration also detects broad multiphasic complexes whose main peak
    # alone is narrow. Near-identical local morphology protects stable BBB.
    capped({"qrs_width_ms": 1}, -110.0, 80.0, ventricular_ectopic=0.025)
    hinge({"qrs_corr_local": 1}, -0.97, ventricular_ectopic=-40.0)
    # Low area relative to peak-to-peak voltage suggests a brief activation,
    # even if the slope-based total width includes unrelated deflections.
    capped({"qrs_ptp_mv": 40.0, "qrs_area_abs_mvms": -1}, 0.0, 80.0,
           ventricular_ectopic=-0.03)
    # Broad integrated activation plus early timing can identify ventricular
    # beats even when frequent ectopy has become the local shape template.
    capped({"qrs_area_abs_mvms": 0.02, "qrs_ptp_mv": -1.0,
            "rr_prev_ratio": -2.0}, 1.1, 2.0, ventricular_ectopic=1.0)

    # Fusion combines altered morphology with relatively narrow activation.
    capped({"qrs_corr_local": -1}, 0.98, 1.80, fusion=3.5)
    capped({"qrs_width_ratio": 1}, -1.05, 0.50, fusion=2.0)
    hinge({"qrs_width_ratio": 1}, -1.8, fusion=-3.0)
    hinge({"r_halfwidth_ms": 1}, -32.0, fusion=-0.08)
    capped({"qrs_width_ms": 1}, -90.0, 60.0, fusion=0.01)
    hinge({"qrs_width_ms": 1}, -190.0, fusion=-0.015)

    return {"W0": W0, "b": b, "W1": np.asarray(rows),
            "b1": np.asarray(offsets), "W2": np.asarray(outputs).T}
