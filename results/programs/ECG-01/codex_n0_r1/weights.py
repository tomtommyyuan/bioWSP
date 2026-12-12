"""Hand-set ECG rules expressed as a single ReLU hidden layer.

All thresholds and scores are fixed physiological heuristics. There is no
training, parameter search, data access, or randomness in this module.
"""

import numpy as np


def build(features, classes):
    feature_index = {name: i for i, name in enumerate(features)}
    class_index = {name: i for i, name in enumerate(classes)}
    n_features = len(features)
    n_classes = len(classes)

    normal = "normal"
    supraventricular = "supraventricular_ectopic"
    ventricular = "ventricular_ectopic"
    fusion = "fusion"

    W0 = np.zeros((n_classes, n_features), dtype=np.float64)
    b = np.zeros(n_classes, dtype=np.float64)
    # The normal score is the reference. Positive ectopic evidence must
    # overcome these offsets; rarity warrants particular care for fusion.
    for name, offset in (
        (normal, 0.0),
        (supraventricular, -1.85),
        (ventricular, -2.85),
        (fusion, -2.65),
    ):
        b[class_index[name]] = offset

    hidden_rows = []
    hidden_biases = []
    output_columns = []

    def ramp(expression, start, span, s=0.0, v=0.0, f=0.0):
        """Add scores times clip((expression @ x - start) / span, 0, 1).

        relu(z) - relu(z - 1) implements a bounded ramp exactly. Capping
        evidence prevents an extreme measurement from dominating a beat.
        """
        row = np.zeros(n_features, dtype=np.float64)
        for name, coefficient in expression.items():
            row[feature_index[name]] = coefficient / span
        effect = np.zeros(n_classes, dtype=np.float64)
        effect[class_index[supraventricular]] = s
        effect[class_index[ventricular]] = v
        effect[class_index[fusion]] = f
        hidden_rows.extend((row, row.copy()))
        hidden_biases.extend((-start / span, -start / span - 1.0))
        output_columns.extend((effect, -effect))

    # Timing relative to this patient's current rhythm. Prematurity with a
    # preserved QRS is the principal evidence for a supraventricular beat.
    ramp({"rr_prev_ratio": -1.0}, -0.94, 0.24,
         s=3.10, v=0.50, f=-0.50)
    ramp({"rr_prev_ratio": -1.0}, -0.72, 0.20,
         s=0.15, v=0.25, f=-0.35)
    # Two short adjacent intervals provide less evidence for an isolated
    # premature beat than a short interval followed by recovery.
    ramp({"rr_next_ratio": -1.0}, -0.90, 0.30,
         s=-1.10, v=-0.20, f=-0.10)
    ramp({"rr_next_ratio": 1.0}, 1.03, 0.32,
         s=-0.15, v=0.60, f=-0.35)
    # A PVC often has prev + next approximately 2 * local RR. A shorter
    # total supports sinus-node resetting by an atrial premature beat.
    ramp({"rr_prev_ratio": -1.0, "rr_next_ratio": -1.0}, -1.94, 0.34,
         s=0.60, v=-0.25, f=-0.10)
    ramp({"rr_next_ratio": 1.0, "rr_prev_ratio": -1.0}, 0.12, 0.55,
         s=0.30, v=0.20)
    # A small absolute advance, including detector jitter, is weaker evidence.
    ramp({"rr_prev_ms": 1.0, "rr_local_ms": -1.0}, -80.0, 80.0,
         s=-0.60)

    # A changed or absent P wave is supporting evidence, not a sufficient
    # reason on its own to label a beat supraventricular.
    ramp({"p_corr_local": -1.0}, -0.88, 1.0, s=0.65, v=0.05)
    ramp({"p_corr_local": 1.0}, 0.94, 0.05, s=-0.30)

    # Local QRS morphology is essential: stable bundle-branch block belongs
    # to normal. A small but definite change permits fusion; larger changes
    # increasingly favour ventricular ectopy and suppress the other types.
    ramp({"qrs_corr_local": -1.0}, -0.985, 0.04,
         s=-0.20, v=0.35, f=2.10)
    ramp({"qrs_corr_local": -1.0}, -0.97, 0.47,
         s=-2.10, v=3.35, f=0.60)
    ramp({"qrs_corr_local": -1.0}, -0.75, 0.75,
         s=-0.40, v=1.20, f=-2.00)
    ramp({"qrs_corr_local": 1.0}, 0.965, 0.03,
         s=0.15, v=-1.50, f=-0.80)

    # Relative widening has more influence than absolute QRS extent. Extreme
    # widening favours PVCs over the intermediate morphology of fusion.
    ramp({"qrs_width_ratio": 1.0}, 1.10, 0.65,
         s=-0.65, v=1.20, f=1.30)
    ramp({"qrs_width_ratio": 1.0}, 1.80, 0.90,
         s=-0.20, v=0.35, f=-1.15)
    ramp({"r_halfwidth_ms": 1.0}, 29.0, 36.0,
         s=-0.35, v=1.00, f=0.85)
    ramp({"r_halfwidth_ms": 1.0}, 65.0, 35.0,
         v=0.50, f=-0.85)
    # The supplied slope-extent measurement is not a clinical QRS duration;
    # it can include other deflections, so its contribution is deliberately
    # smaller than that of local similarity or main-deflection width.
    ramp({"qrs_width_ms": 1.0}, 85.0, 75.0,
         s=-0.10, v=0.40, f=0.25)
    ramp({"qrs_width_ms": 1.0}, 170.0, 80.0,
         v=0.25, f=-0.40)

    # Area in excess of amplitude times 40 ms, and a low slope relative to
    # amplitude, offer additional evidence for slow ventricular activation.
    # These are linear comparisons, avoiding an unsupported input division.
    ramp({"qrs_area_abs_mvms": 1.0, "qrs_ptp_mv": -40.0}, 0.0, 70.0,
         s=-0.15, v=0.45, f=0.30)
    ramp({"qrs_ptp_mv": 40.0, "qrs_max_slope_mv_s": -1.0}, 0.0, 65.0,
         s=-0.10, v=0.30, f=0.15)

    # Negative dominant deflections are weak supporting evidence in MLII.
    # They cannot overcome the normal offset and local-similarity protection
    # on their own; lead polarity and bundle-branch block also cause them.
    ramp({"r_amp_mv": -1.0}, 0.50, 1.20, v=0.25)
    ramp({"qrs_area_net_mvms": -1.0, "qrs_area_abs_mvms": -0.25},
         0.0, 70.0, v=0.20)
    ramp({"r_halfwidth_ms": -1.0}, -27.0, 12.0, f=-0.45)

    return {
        "W0": W0,
        "b": b,
        "W1": np.stack(hidden_rows),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": np.stack(output_columns, axis=1),
    }
