import numpy as np


def build(features, classes):
    """Build a deterministic, hand-specified steatosis score; never fit anything.

    Each curve is constant outside its specified knots. Inside, straight lines
    join the specified values. A change in slope is exactly one ReLU unit.
    The log curves use analytic values at fixed, medically plausible knots.
    """
    if len(features) != 114 or len(set(features)) != 114:
        raise ValueError('Expected 114 distinct input features.')
    if len(classes) != 2 or set(classes) != {
        'cap_below_274', 'cap_274_or_more'
    }:
        raise ValueError('Unexpected classes.')

    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index('cap_274_or_more')
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    rows, biases, output_weights = [], [], []

    # The intercept only chooses an operating threshold, not the ranking.
    # The reference adult has moderate adiposity and otherwise ordinary labs.
    b[positive] = -0.60
    W0[positive, idx['male']] = 0.12
    W0[positive, idx['told_diabetes']] = 0.42
    W0[positive, idx['told_borderline_diabetes']] = 0.20

    def curve(coefficients, knots, values, reference, offset=0.0):
        """Add f(sum(a_i*x_i) + offset) - f(reference) to the score."""
        knots = np.asarray(knots, dtype=np.float64)
        values = np.asarray(values, dtype=np.float64)
        if len(knots) != len(values) or np.any(np.diff(knots) <= 0):
            raise ValueError('Invalid hand-specified curve.')
        slopes = np.diff(values) / np.diff(knots)
        changes = np.diff(np.concatenate(([0.0], slopes, [0.0])))
        b[positive] += values[0] - np.interp(reference, knots, values)
        for knot, change in zip(knots, changes):
            if change == 0.0:
                continue
            row = np.zeros(len(features), dtype=np.float64)
            for name, coefficient in coefficients.items():
                row[idx[name]] = coefficient
            rows.append(row)
            biases.append(offset - knot)
            output_weights.append(change)

    def univariate(name, knots, values, reference):
        curve({name: 1.0}, knots, values, reference)

    def log_curve(name, knots, coefficient, reference):
        # Interpolating specified log values is an algebraic construction,
        # not regression or optimization on examples.
        values = coefficient * np.log(np.asarray(knots, dtype=np.float64))
        univariate(name, knots, values, reference)

    # Overall and central adiposity carry most of the score. Effects taper
    # at severe obesity. Waist is adjusted mildly for skeletal size:
    # adjusted_waist = waist - 0.2 * (height - 165), all lengths in cm.
    univariate('BMI', [16, 35, 45, 55], [0, 2.28, 2.88, 3.08], 27)
    curve(
        {'waist_circumference': 1.0, 'height': -0.20},
        [55, 115, 135, 155], [0, 3.12, 3.64, 3.84],
        reference=95, offset=33.0,
    )

    # Risk increases from adolescence into middle age; extrapolating that
    # increase indefinitely into old age would be inappropriate.
    univariate(
        'age', [12, 18, 35, 55, 70, 80],
        [-0.65, -0.45, -0.10, 0.18, 0.22, 0.10], 45,
    )

    # ALT predominance is more characteristic of metabolic fatty liver than
    # an isolated AST elevation. Approximately:
    # 0.70*log(ALT/20) + 0.55*log(ALT/AST).
    # Caps prevent hepatitis, muscle injury, or extreme enzyme values from
    # determining the score without substantial metabolic evidence.
    log_curve('ALT', [6, 12, 20, 35, 60, 100], 1.25, 20)
    log_curve('AST', [8, 15, 25, 45, 80, 120], -0.55, 20)
    log_curve('GGT', [6, 12, 25, 50, 100, 160], 0.40, 20)
    log_curve('triglycerides', [30, 60, 100, 150, 250, 400, 600], 0.60, 110)

    # Glycemic indicators overlap, so each receives a restrained effect.
    # HbA1c's imputed value (5.4) has exactly zero contribution. Casual
    # serum glucose contributes only above 110 mg/dL, with a small cap.
    univariate(
        'HbA1c', [4.5, 5.4, 5.7, 6.5, 8.0, 10.0],
        [-0.10, 0.0, 0.12, 0.44, 0.67, 0.77], 5.4,
    )
    univariate(
        'serum_glucose', [90, 110, 180, 300],
        [0.0, 0.0, 0.245, 0.365], 95,
    )

    # Small supporting effects for insulin resistance and inflammation.
    # They are deliberately weaker than adiposity, ALT, and triglycerides.
    univariate('uric_acid', [3, 9], [-0.23, 0.37], 5.3)
    univariate('WBC', [4, 11], [-0.12, 0.16], 7)

    # Unused measurements and every missingness flag retain zero weights.
    # In particular, fasting-subsample membership is not a risk predictor.
    H = len(rows)
    if not 1 <= H <= 64:
        raise ValueError('Hidden-layer size exceeds the task specification.')
    W2 = np.zeros((2, H), dtype=np.float64)
    W2[positive] = np.asarray(output_weights, dtype=np.float64)
    return {
        'W0': W0,
        'b': b,
        'W1': np.stack(rows),
        'b1': np.asarray(biases, dtype=np.float64),
        'W2': W2,
    }
