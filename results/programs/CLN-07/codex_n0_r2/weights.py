import numpy as np


def build(features, classes):
    """Compile a hand-specified steatosis score into the permitted network.

    No estimation, participant data, randomness, or I/O is used here. All
    curves below are clinical priors, not fitted coefficients. The score is
    intended for ranking and is not a calibrated disease probability.
    """
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index('cap_274_or_more')
    negative = classes.index('cap_below_274')
    if len(features) != 114 or len(idx) != 114 or len(classes) != 2:
        raise ValueError('Expected 114 distinct features and two classes')

    linear = np.zeros(len(features), dtype=np.float64)
    intercept = -0.35
    hidden_rows, hidden_biases, hidden_weights = [], [], []

    def curve(terms, knots, values, reference, missing=None):
        """Add a centered piecewise-linear curve with constant outer tails.

        terms describes an affine projection without a constant. A missing
        pair (indicator name, imputed projection) removes the contribution
        of a fixed imputation exactly. This is used only for single-input
        curves whose imputed projection is independent of other inputs.
        """
        nonlocal intercept
        knots = np.asarray(knots, dtype=np.float64)
        values = np.asarray(values, dtype=np.float64)
        if len(knots) != len(values) or np.any(np.diff(knots) <= 0):
            raise ValueError('Curve knots must be strictly increasing')
        slopes = np.diff(values) / np.diff(knots)
        changes = np.diff(np.concatenate(([0.0], slopes, [0.0])))
        center = float(np.interp(reference, knots, values))
        intercept += float(values[0]) - center
        for knot, change in zip(knots, changes):
            if change == 0.0:
                continue
            row = np.zeros(len(features), dtype=np.float64)
            for name, coefficient in terms.items():
                row[idx[name]] = coefficient
            hidden_rows.append(row)
            hidden_biases.append(-float(knot))
            hidden_weights.append(float(change))
        if missing is not None:
            name, imputed = missing
            linear[idx[name]] -= float(np.interp(imputed, knots, values)) - center

    def log_curve(name, knots, coefficient, reference, imputed):
        # Logs are evaluated only on fixed knots while constructing weights.
        # Participant inputs pass exclusively through affine maps and ReLU.
        values = coefficient * np.log(np.asarray(knots, dtype=np.float64))
        curve({name: 1.0}, knots, values, reference,
              missing=(name + '_missing', imputed))

    # Overall adiposity: strong in the usual range, flattening in severe
    # obesity so an extreme anthropometric value cannot dominate the score.
    curve({'BMI': 1.0},
          [14.0, 30.0, 40.0, 50.0, 60.0],
          [-2.24, 0.32, 1.52, 2.12, 2.32], 28.0)

    # A 165 cm reference height converts the following knots to normalized
    # waists of 55, 110, and 150 cm. The partial height correction avoids
    # interpreting the same absolute waist identically across body sizes.
    waist_knots = np.array([55.0, 110.0, 150.0]) - 0.35 * 165.0
    curve({'waist_circumference': 1.0, 'height': -0.35},
          waist_knots, [0.0, 3.30, 4.50], 97.0 - 0.35 * 165.0)

    # At fixed waist and BMI, a larger hip modestly favors peripheral fat.
    curve({'hip_circumference': 1.0},
          [75.0, 145.0], [0.375, -0.675], 100.0,
          missing=('hip_circumference_missing', 100.0))

    # Risk rises through middle age and then levels off. No adult ALP
    # threshold is applied to the adolescents included in this task.
    curve({'age': 1.0}, [12.0, 50.0, 65.0, 80.0],
          [-0.858, 0.130, 0.250, 0.100], 45.0)
    linear[idx['male']] += 0.18

    # Fatty Liver Index-inspired directions, with attenuated lipid/GGT
    # weights because ALT and glycemic information are also represented.
    log_curve('triglycerides', [35, 60, 100, 170, 300, 600],
              0.65, 120.0, 120.0)
    log_curve('GGT', [7, 12, 20, 35, 65, 120, 240],
              0.40, 22.0, 25.0)

    # ALT is more informative for metabolic liver injury than AST. The
    # combination is 0.65 log(ALT) + 0.30 log(ALT/AST), approximately.
    # Both curves saturate: marked enzyme release has many other causes.
    log_curve('ALT', [6, 10, 17, 28, 45, 75, 125, 200],
              0.95, 20.0, 25.0)
    log_curve('AST', [10, 18, 30, 50, 90],
              -0.30, 22.0, 25.0)

    # Reported diabetes retains an effect even when treatment normalizes
    # current glycemia. Continuous glycemic effects are deliberately small
    # and saturating because these predictors overlap.
    linear[idx['told_diabetes']] += 0.42
    linear[idx['told_borderline_diabetes']] += 0.18
    curve({'HbA1c': 1.0}, [4.5, 5.4, 5.7, 6.5, 8.5],
          [-0.07, 0.0, 0.09, 0.45, 0.65], 5.4,
          missing=('HbA1c_missing', 5.4))
    curve({'serum_glucose': 1.0}, [80, 95, 110, 160, 240],
          [-0.025, 0.0, 0.04, 0.24, 0.32], 95.0,
          missing=('serum_glucose_missing', 95.0))

    # Weak supporting signals for the insulin-resistance phenotype.
    # Uric acid is centered after a modest physiological sex adjustment.
    curve({'uric_acid': 1.0, 'male': -0.7},
          [3.0, 8.5], [-0.22, 0.33], 5.2)
    curve({'WBC': 1.0}, [4.0, 11.0], [-0.12, 0.16], 7.0,
          missing=('WBC_missing', 7.0))

    # Fasting glucose is deliberately unused: its subsample indicator is
    # not biological evidence, and glycemia is already represented above.
    # All other unused measurements and their indicators have zero weights.
    hidden_count = len(hidden_rows)
    if not 1 <= hidden_count <= 64:
        raise ValueError('Hidden-layer width exceeds the task limit')
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    W2 = np.zeros((2, hidden_count), dtype=np.float64)
    # Symmetric logits make the positive-minus-negative difference equal
    # to the specified score, including when class names are reordered.
    for row, sign in ((positive, 0.5), (negative, -0.5)):
        W0[row] = sign * linear
        b[row] = sign * intercept
        W2[row] = sign * np.asarray(hidden_weights, dtype=np.float64)
    return {'W0': W0, 'b': b,
            'W1': np.asarray(hidden_rows, dtype=np.float64),
            'b1': np.asarray(hidden_biases, dtype=np.float64),
            'W2': W2}
