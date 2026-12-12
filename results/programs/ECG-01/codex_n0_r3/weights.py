"""Hand-written ECG rules represented by a single bounded ReLU layer.

All thresholds and coefficients below are fixed clinical heuristics.  There is
no estimation from examples, random initialization, or external state.
"""

import numpy as np


def build(features, classes):
    """Return class logits, with normal as the zero-score reference class."""
    fi = {name: i for i, name in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    normal = "normal"
    supra = "supraventricular_ectopic"
    vent = "ventricular_ectopic"
    fusion = "fusion"

    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    # Evidence must overcome a class-specific threshold.  These are heuristic
    # decision thresholds, not fitted priors or calibrated probabilities.
    b[ci[normal]] = 0.0
    b[ci[supra]] = -1.90
    b[ci[vent]] = -2.55
    b[ci[fusion]] = -2.85
    hidden_weights = []
    hidden_biases = []
    output_weights = []

    def ramp(terms, low, high, scores, offset=0.0):
        """Add scores * clip((terms @ x + offset - low)/(high-low), 0, 1).

        Two ReLUs implement each bounded ramp exactly.  Saturation prevents
        an extreme measurement from overwhelming all other evidence.
        """
        span = high - low
        assert span > 0.0
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in terms.items():
            row[fi[name]] = coefficient / span
        out = np.zeros(len(classes), dtype=np.float64)
        for name, coefficient in scores.items():
            out[ci[name]] = coefficient
        hidden_weights.extend((row, row.copy()))
        hidden_biases.extend(((offset - low) / span,
                              (offset - high) / span))
        output_weights.extend((out, -out))

    # Timing relative to the patient's local rhythm.  Prematurity is strongest
    # evidence for S when subsequent morphology penalties remain small.
    ramp({"rr_prev_ratio": -1.0}, -0.94, -0.72,
         {supra: 3.10, vent: 0.75})
    ramp({"rr_prev_ratio": -1.0}, -0.74, -0.50,
         {supra: 0.65, vent: 0.15, fusion: -0.25})
    ramp({"rr_next_ratio": 1.0, "rr_prev_ratio": -1.0}, 0.12, 0.52,
         {supra: 0.45, vent: 0.25})
    ramp({"rr_next_ratio": 1.0}, 1.08, 1.50,
         {supra: -0.10, vent: 0.45, fusion: -0.20})
    # An incomplete compensatory cycle supports a sinus-resetting atrial beat.
    ramp({"rr_prev_ratio": -1.0, "rr_next_ratio": -1.0}, -1.92, -1.52,
         {supra: 0.40, fusion: -0.10})

    # The pre-QRS window is only an imperfect proxy for atrial activity: its
    # correlation can change with PR timing or contamination by a prior T wave.
    ramp({"p_corr_local": -1.0}, -0.88, -0.30,
         {supra: 0.50, vent: 0.10, fusion: -0.05})
    ramp({"p_ptp_mv": -1.0}, -0.100, -0.035, {supra: 0.10})

    # Template departure is more useful than absolute QRS width because the
    # normal class includes bundle-branch blocks.  Mild departure supports an
    # intermediate fusion morphology; larger departure shifts support to V.
    ramp({"qrs_corr_local": -1.0}, -0.985, -0.90,
         {supra: -1.10, vent: 1.00, fusion: 2.35})
    ramp({"qrs_corr_local": -1.0}, -0.90, -0.50,
         {supra: -1.90, vent: 3.10, fusion: -1.75})
    ramp({"qrs_corr_local": -1.0}, -0.55, 0.10,
         {supra: -0.50, vent: 0.65, fusion: -1.20})

    # A change in either direction can be ectopic, though additional width is
    # stronger ventricular evidence than narrowing of a pre-existing block.
    ramp({"qrs_width_ratio": 1.0}, 1.10, 1.65,
         {supra: -0.65, vent: 1.15})
    ramp({"qrs_width_ratio": -1.0}, -0.90, -0.60,
         {supra: -0.35, vent: 0.40, fusion: -0.65})
    ramp({"r_halfwidth_ms": 1.0}, 35.0, 65.0,
         {supra: -0.35, vent: 0.65})
    # This measured width is a slope envelope, not a clinical QRS-duration
    # annotation, so its absolute value receives little weight.
    ramp({"qrs_width_ms": 1.0}, 95.0, 155.0,
         {supra: -0.10, vent: 0.20})

    # Area and slope compared with peak-to-peak amplitude provide approximate
    # evidence for a broad, slowly conducting deflection without division.
    ramp({"qrs_area_abs_mvms": 1.0, "qrs_ptp_mv": -40.0}, 15.0, 100.0,
         {supra: -0.15, vent: 0.50, fusion: -0.15})
    ramp({"qrs_ptp_mv": 45.0, "qrs_max_slope_mv_s": -1.0}, 20.0, 95.0,
         {vent: 0.25})

    # Fusion occupies an intermediate region: a changed template and modest
    # widening, with penalties for very wide or markedly premature beats.
    # Neither slight widening nor slight template change suffices alone.
    ramp({"qrs_width_ratio": 1.0}, 1.02, 1.30, {fusion: 1.35})
    ramp({"qrs_width_ratio": 1.0}, 1.50, 2.10, {fusion: -1.60})
    ramp({"r_halfwidth_ms": 1.0}, 28.0, 42.0, {fusion: 0.40})
    ramp({"r_halfwidth_ms": 1.0}, 48.0, 78.0, {fusion: -1.20})
    ramp({"rr_prev_ratio": -1.0}, -0.90, -0.65, {fusion: -1.50})

    # Joint ventricular evidence.  The first expression is
    # (0.86-prev) + 0.70*(0.94-corr) + 0.20*(width_ratio-1).
    ramp({"rr_prev_ratio": -1.0, "qrs_corr_local": -0.70,
          "qrs_width_ratio": 0.20}, 0.10, 0.40, {vent: 0.80},
         offset=1.318)
    # Approximately compensatory timing is more persuasive when the shape
    # also changes.  This is a soft combination, not a hard timing requirement.
    # (prev+next-2) + .8*(.9-prev) + .7*(.9-corr) + .15*(width_ratio-1)
    ramp({"rr_prev_ratio": 0.20, "rr_next_ratio": 1.0,
          "qrs_corr_local": -0.70, "qrs_width_ratio": 0.15},
         0.05, 0.45, {supra: -0.15, vent: 0.55, fusion: -0.10},
         offset=-0.80)

    # Very broad absolute morphology can still support V when frequent
    # ventricular beats have themselves influenced the local template.
    ramp({"r_halfwidth_ms": 1.0, "qrs_area_abs_mvms": 0.12,
          "qrs_ptp_mv": -8.0, "qrs_max_slope_mv_s": -0.12},
         60.0, 100.0, {vent: 1.45})
    # Discordant ST/T polarity adds only weak evidence, and only jointly with
    # broad depolarization.  Inversion by itself does not imply a PVC.
    ramp({"r_halfwidth_ms": 1.0, "r_amp_mv": -14.0, "stt_mean_mv": 25.0},
         70.0, 105.0, {vent: 0.75})
    ramp({"r_halfwidth_ms": 1.0, "r_amp_mv": 14.0, "stt_mean_mv": -25.0},
         85.0, 120.0, {vent: 0.75})

    W1 = np.asarray(hidden_weights, dtype=np.float64)
    b1 = np.asarray(hidden_biases, dtype=np.float64)
    W2 = np.asarray(output_weights, dtype=np.float64).T
    assert 1 <= len(b1) <= 64
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
