"""Hand-specified antepartum NICU risk; no fitting or external inputs."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    if len(idx) != 13 or set(idx) != {
        "MAGER", "BMI", "PRIORLIVE", "PRIORDEAD", "PRIORTERM",
        "RF_PDIAB", "RF_PHYPE", "missing__BMI", "missing__PRIORLIVE",
        "missing__PRIORDEAD", "missing__PRIORTERM", "missing__RF_PDIAB",
        "missing__RF_PHYPE",
    }:
        raise ValueError("Expected the 13 antepartum features")
    if len(classes) != 2 or set(classes) != {"no_nicu", "nicu"}:
        raise ValueError("Expected no_nicu and nicu classes")

    positive = classes.index("nicu")
    w0 = np.zeros((2, len(features)), dtype=np.float64)
    bias = np.zeros(2, dtype=np.float64)
    bias[positive] = -2.70  # Ranking is independent of this intercept.
    rows, offsets, output_weights = [], [], []

    def hinge(coefficients, offset, weight):
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in coefficients.items():
            row[idx[name]] = value
        rows.append(row)
        offsets.append(offset)
        output_weights.append(weight)

    def curve(name, knots, effects, missing_effect=None):
        """Encode a bounded piecewise-linear log-odds contribution.

        Knot positions and effects below are chosen by hand. Slopes and
        their changes are just the algebraic conversion to a ReLU network.
        Outside the outer knots the curve is constant. For an imputed
        field, the missing flag disables its hinges and replaces its
        entire contribution with the stated missing_effect.
        """
        coefficients = {name: 1.0}
        bias[positive] += effects[0]
        if missing_effect is not None:
            missing = "missing__" + name
            # All documented imputation medians are near zero. Shifting by
            # 64 puts a missing field below its first knot, even allowing
            # for the rounding of medians in TASK.md.
            coefficients[missing] = -64.0
            w0[positive, idx[missing]] += missing_effect - effects[0]
        previous_slope = 0.0
        for j, knot in enumerate(knots):
            slope = (
                (effects[j + 1] - effects[j]) / (knots[j + 1] - knot)
                if j + 1 < len(knots) else 0.0
            )
            hinge(coefficients, -knot, slope - previous_slope)
            previous_slope = slope

    # Modest U-shaped age effect, with a steeper increase at advanced ages.
    # The thresholds are standardized coordinates, not ages in years.
    curve(
        "MAGER",
        (-2.80, -1.65, -0.75, 0.45, 1.05, 1.80, 2.60, 3.50),
        (0.32, 0.12, 0.00, 0.03, 0.13, 0.32, 0.64, 0.85),
    )
    # Low BMI and progressively greater obesity both increase risk.
    curve(
        "BMI",
        (-2.00, -1.40, -0.95, -0.40, 0.35, 1.10, 1.85, 3.35, 5.00),
        (0.40, 0.16, 0.03, 0.00, 0.12, 0.25, 0.40, 0.64, 0.80),
        missing_effect=0.16,
    )
    # Zero prior live births is about -0.85; one is about -0.10.
    # A previous live birth is reassuring; very high parity adds risk.
    curve(
        "PRIORLIVE",
        (-0.85, -0.10, 0.65, 1.40, 2.15, 3.65, 5.90),
        (0.17, 0.00, 0.01, 0.055, 0.12, 0.25, 0.42),
        missing_effect=0.16,
    )
    # A previous death is more informative than an additional termination.
    # Both history effects saturate, so extreme counts cannot dominate.
    curve(
        "PRIORDEAD",
        (-0.08, 5.82, 11.72, 23.52),
        (0.00, 0.55, 0.75, 0.90),
        missing_effect=0.07,
    )
    curve(
        "PRIORTERM",
        (-0.48, 0.97, 2.42, 5.32, 11.12),
        (0.00, 0.12, 0.20, 0.28, 0.34),
        missing_effect=0.07,
    )
    # These are standardized binary inputs. Mapping their negative and
    # positive levels to a unit ramp avoids treating one SD as one disease.
    curve(
        "RF_PDIAB", (-0.11, 9.37), (0.00, 1.25),
        missing_effect=0.05,
    )
    curve(
        "RF_PHYPE", (-0.17, 5.80), (0.00, 1.10),
        missing_effect=0.06,
    )

    # A small additional age effect for mothers without prior live births.
    # With one prior birth, the hinge moves beyond ordinary maternal ages.
    # The second hinge caps the extra contribution at 0.18 log-odds units.
    age_first_birth = {
        "MAGER": 1.0,
        "PRIORLIVE": -4.0,
        "missing__PRIORLIVE": -64.0,
    }
    hinge(age_first_birth, -0.95 - 4.0 * 0.85, 0.12)
    hinge(age_first_birth, -0.95 - 4.0 * 0.85 - 1.50, -0.12)

    w2 = np.zeros((2, len(rows)), dtype=np.float64)
    w2[positive] = output_weights
    return {
        "W0": w0,
        "b": bias,
        "W1": np.asarray(rows, dtype=np.float64),
        "b1": np.asarray(offsets, dtype=np.float64),
        "W2": w2,
    }
