"""A manually specified ECG morphology and timing classifier; no fitting."""

import numpy as np


def build(features, classes):
    fi = {name: i for i, name in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    n, s, v, f = (ci[name] for name in (
        "normal", "supraventricular_ectopic", "ventricular_ectopic", "fusion"
    ))
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    b[s], b[v], b[f] = -.90, -1.70, -1.50
    rows, biases, outputs = [], [], []

    def hinge(terms, bias, scores):
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in terms.items():
            row[fi[name]] = value
        out = np.zeros(len(classes), dtype=np.float64)
        for cls, value in scores.items():
            out[cls] = value
        rows.append(row)
        biases.append(bias)
        outputs.append(out)

    def ramp(terms, bias, cap, scores):
        # relu(z) - relu(z-cap) bounds each piece of evidence.
        hinge(terms, bias, scores)
        hinge(terms, bias - cap, {cls: -value for cls, value in scores.items()})

    # A short coupling interval supports ectopy. A following pause is more
    # suggestive of a ventricular origin than of a sinus-node-resetting PAC.
    ramp({"rr_prev_ratio": -1}, .98, .40, {s: 8, v: 2, f: .5})
    ramp({"rr_next_ratio": 1}, -1.08, .80, {v: 1.2})
    ramp({"rr_next_ratio": 1, "rr_prev_ratio": -1}, -.05, .60, {s: 3})

    # Morphology relative to this patient's usual QRS is the central cue.
    # Fixed broadness alone cannot distinguish a PVC from a bundle branch block.
    ramp({"qrs_corr_local": -1}, .98, 1.50, {s: -6, v: 4.5})
    ramp({"qrs_corr_local": -1}, .98, .48, {f: 5})
    ramp({"qrs_corr_local": -1}, .50, 1.50, {f: -5})
    ramp({"qrs_width_ratio": 1}, -1.08, .80, {s: -.6, v: .9, f: 2})
    ramp({"qrs_width_ratio": 1}, -1.80, 1.50, {s: -.5, v: .5, f: -1})
    ramp({"r_halfwidth_ms": 1}, -32, 45, {s: -.045, v: .040, f: .016})
    ramp({"qrs_width_ms": 1}, -95, 90, {v: .003, f: .002})

    # P-wave discordance supports a supraventricular origin. Bound its effect
    # because fixed pre-QRS windows can be unreliable in irregular rhythms.
    ramp({"p_corr_local": -1}, .85, .50, {s: 5.5})
    ramp({"p_corr_local": -1}, .85, 1.50, {v: .2, f: -1.5})
    ramp({"p_ptp_mv": -1}, .07, .06, {s: -4, v: 1})
    ramp({"p_corr_local": 1}, -.80, .20, {f: 2})

    # Large area with slow slopes and a changed template supports ventricular
    # activation. The template term reduces the effect for stable broad QRSs.
    ramp({"qrs_area_abs_mvms": .012, "qrs_max_slope_mv_s": -.008,
          "qrs_corr_local": -1.2}, -.40, 1.50, {s: -.8, v: 1.2})
    # A stable patient-specific template protects broad bundle-branch-block
    # beats from being called ventricular ectopy on absolute width alone.
    ramp({"qrs_corr_local": 1}, -.97, .03, {v: -25})

    # A sharp main deflection inside a long measured QRS can occur with
    # aberrant supraventricular conduction or a partly normal fusion complex.
    ramp({"qrs_width_ms": .015, "r_halfwidth_ms": -.06,
          "qrs_width_ratio": .7, "qrs_corr_local": -.7}, -.65, 1, {s: 1, f: .3})

    return {
        "W0": W0, "b": b,
        "W1": np.asarray(rows), "b1": np.asarray(biases),
        "W2": np.asarray(outputs).T,
    }
