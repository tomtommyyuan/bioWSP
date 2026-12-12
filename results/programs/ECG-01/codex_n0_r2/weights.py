"""Hand-set ECG rules expressed as a single hidden layer of bounded ramps.

No parameters are learned. Thresholds use the physical units and local ratios
specified in TASK.md. Each ramp is two ReLUs, shared between the class scores.
"""

import numpy as np


def build(features, classes):
    feature_index = {name: i for i, name in enumerate(features)}
    class_index = {name: i for i, name in enumerate(classes)}
    expected_classes = {
        "normal", "supraventricular_ectopic", "ventricular_ectopic", "fusion"
    }
    if len(features) != 17 or len(feature_index) != 17:
        raise ValueError("Expected 17 distinct ECG features")
    if len(classes) != 4 or set(classes) != expected_classes:
        raise ValueError("Unexpected ECG classes")

    # Normal is the zero-score reference. Rare classes need positive evidence.
    bias = np.zeros(len(classes), dtype=np.float64)
    bias[class_index["supraventricular_ectopic"]] = -2.2
    bias[class_index["ventricular_ectopic"]] = -2.5
    bias[class_index["fusion"]] = -2.6
    hidden_weights = []
    hidden_biases = []
    output_weights = []

    def ramp(terms, offset, span, *, s=0.0, v=0.0, f=0.0):
        """Add score * clip((sum(terms*x) + offset) / span, 0, 1)."""
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in terms.items():
            row[feature_index[name]] = coefficient / span
        score = np.zeros(len(classes), dtype=np.float64)
        score[class_index["supraventricular_ectopic"]] = s
        score[class_index["ventricular_ectopic"]] = v
        score[class_index["fusion"]] = f
        hidden_weights.extend((row, row.copy()))
        hidden_biases.extend((offset / span, offset / span - 1.0))
        output_weights.extend((score, -score))

    # A premature beat with preserved ventricular activation suggests an atrial
    # or junctional origin. Very short intervals provide additional evidence.
    ramp({"rr_prev_ratio": -1.0}, 0.95, 0.25, s=3.6, v=0.3, f=-0.8)
    ramp({"rr_prev_ratio": -1.0}, 0.72, 0.22, s=0.7, v=0.3, f=-0.9)

    # Recovery and approximate compensatory timing. The two-interval sum is
    # expressed relative to the local rhythm, not to an absolute heart rate.
    ramp({"rr_next_ratio": -1.0}, 0.90, 0.25, s=-1.0, f=-0.2)
    ramp({"rr_next_ratio": 1.0}, -1.05, 0.40, s=0.4, v=0.8, f=-0.2)
    ramp({"rr_prev_ratio": -1.0, "rr_next_ratio": -1.0},
         1.92, 0.35, s=0.5, v=-0.5, f=-0.3)
    ramp({"rr_prev_ratio": 1.0, "rr_next_ratio": 1.0},
         -1.93, 0.22, s=-0.6, v=0.4)

    # The local QRS template is the main morphology reference. Intermediate
    # differences favor fusion; larger changes increasingly favor ventricular
    # ectopy. Small differences alone do not overcome the fusion intercept.
    ramp({"qrs_corr_local": -1.0}, 0.985, 0.105, s=-1.1, v=0.8, f=2.4)
    ramp({"qrs_corr_local": -1.0}, 0.88, 0.38, s=-1.8, v=1.8, f=-1.5)
    ramp({"qrs_corr_local": -1.0}, 0.50, 0.60, s=-0.8, v=1.6, f=-2.0)
    ramp({"qrs_corr_local": 1.0}, -0.94, 0.05, s=0.3, v=-1.0, f=-0.7)

    # Local widening matters more than absolute width: a consistently broad
    # bundle-branch-block complex belongs to the normal class in this task.
    ramp({"qrs_width_ratio": 1.0}, -1.10, 0.40, s=-0.8, v=0.8, f=1.4)
    ramp({"qrs_width_ratio": 1.0}, -1.75, 0.75, s=-0.4, v=0.7, f=-1.4)
    ramp({"qrs_width_ratio": -1.0}, 0.85, 0.30, s=-0.2, v=0.35, f=-0.5)

    # These are measured deflection/slope widths, not clinical QRS durations.
    # They supply supporting evidence and cannot dominate a matching template.
    ramp({"r_halfwidth_ms": 1.0}, -32.0, 28.0, s=-0.2, v=0.65, f=0.55)
    ramp({"r_halfwidth_ms": 1.0}, -68.0, 42.0, s=-0.2, v=0.55, f=-0.8)
    ramp({"qrs_width_ms": 1.0}, -90.0, 60.0, s=-0.15, v=0.3, f=0.3)

    # P-window evidence is deliberately weak: early beats can put the previous
    # T wave in this window, and the window need not contain a distinct P wave.
    ramp({"p_corr_local": -1.0}, 0.80, 0.80, s=0.45, v=0.05)
    ramp({"p_ptp_mv": -1.0}, 0.065, 0.045, s=-0.6)

    # Joint prematurity and morphology evidence helps distinguish a changed
    # ventricular complex from a premature beat with unchanged conduction.
    ramp({"qrs_corr_local": -1.0, "rr_prev_ratio": -1.5},
         2.10, 0.55, s=-0.4, v=1.2, f=-0.5)

    # Broad, slowly changing waveforms have greater area per peak-to-peak
    # amplitude and less slope per amplitude. These linear comparisons avoid
    # division by a small voltage, with bounded, modest contributions.
    ramp({"qrs_area_abs_mvms": 1.0, "qrs_ptp_mv": -45.0},
         0.0, 75.0, s=-0.2, v=0.8, f=0.3)
    ramp({"qrs_ptp_mv": 30.0, "qrs_max_slope_mv_s": -1.0},
         0.0, 50.0, s=-0.2, v=0.4, f=0.1)

    # Sustained ventricular rhythms can become their own local template. A
    # very broad main deflection at a fast local rate supplies extra evidence.
    ramp({"r_halfwidth_ms": 1.0, "rr_local_ms": -0.10},
         -20.0, 30.0, v=2.0, f=-0.5)

    return {
        "W0": np.zeros((len(classes), len(features)), dtype=np.float64),
        "b": bias,
        "W1": np.asarray(hidden_weights, dtype=np.float64),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": np.asarray(output_weights, dtype=np.float64).T,
    }
