"""Hand-specified hepatic steatosis scores; no data access or fitting."""

import numpy as np


class Score:
    """Compile sums of piecewise-linear functions into one ReLU layer."""

    def __init__(self, features):
        self.idx = {name: i for i, name in enumerate(features)}
        self.linear = np.zeros(len(features), dtype=np.float64)
        self.bias = 0.0
        self.hidden = []
        self.hidden_bias = []
        self.output = []

    def add_linear(self, name, coefficient, center=0.0):
        self.linear[self.idx[name]] += coefficient
        self.bias -= coefficient * center

    def hinge(self, terms, threshold, coefficient):
        row = np.zeros_like(self.linear)
        for name, value in terms.items():
            row[self.idx[name]] = value
        self.hidden.append(row)
        self.hidden_bias.append(-threshold)
        self.output.append(coefficient)

    def curve(self, name, knots, values):
        """Linear interpolation, constant outside the specified knot interval."""
        knots = np.asarray(knots, dtype=np.float64)
        values = np.asarray(values, dtype=np.float64)
        slopes = np.diff(values) / np.diff(knots)
        self.bias += float(values[0])
        for knot, change in zip(knots, np.diff(np.r_[0.0, slopes, 0.0])):
            if abs(change) > 1e-12:
                self.hinge({name: 1.0}, float(knot), float(change))

    def log(self, name, knots, coefficient, center=1.0):
        self.curve(name, knots, coefficient * np.log(np.asarray(knots) / center))

    def arrays(self, classes):
        positive = classes.index("cap_274_or_more")
        negative = classes.index("cap_below_274")
        assert len(classes) == 2 and positive != negative
        assert 1 <= len(self.hidden) <= 64
        W0 = np.zeros((2, len(self.linear)), dtype=np.float64)
        b = np.zeros(2, dtype=np.float64)
        W2 = np.zeros((2, len(self.hidden)), dtype=np.float64)
        W0[positive] = self.linear
        b[positive] = self.bias
        W2[positive] = self.output
        return dict(W0=W0, b=b, W1=np.asarray(self.hidden),
                    b1=np.asarray(self.hidden_bias), W2=W2)


def build(features, classes):
    """Expert metabolic score, with adult/adolescent age and enzyme effects."""
    s = Score(features)
    s.bias = -0.85
    s.curve("BMI", (12, 20, 30, 40, 55), (-1.8, -0.75, 0.25, 1.1, 1.7))
    s.curve("waist_circumference", (45, 75, 95, 115, 145, 180),
            (-3.0, -1.2, 0.0, 1.2, 2.4, 2.7))
    s.log("triglycerides", (15, 30, 50, 80, 120, 180, 280, 450, 800), 0.60, 110)
    s.log("GGT", (3, 6, 10, 16, 25, 40, 70, 150, 300), 0.30, 20)
    s.log("ALT", (5, 10, 15, 22, 35, 55, 90, 150), 1.30, 20)
    s.log("AST", (8, 12, 18, 25, 40, 70, 120), -0.60, 22)
    s.curve("age", (12, 20, 45, 60, 80), (-0.85, -0.60, 0.0, 0.22, 0.12))
    s.add_linear("male", -0.15)
    s.add_linear("told_diabetes", 0.65)
    s.add_linear("told_borderline_diabetes", 0.35)
    s.curve("HbA1c", (4.8, 5.4, 5.7, 6.5, 8.5), (-0.18, 0, 0.21, 0.53, 0.73))
    s.curve("serum_glucose", (70, 85, 100, 130, 180, 300),
            (-0.06, -0.06, 0.03, 0.21, 0.36, 0.36))
    s.curve("uric_acid", (2, 4, 7, 10), (-0.22, -0.12, 0.18, 0.33))
    s.add_linear("uric_acid_missing", 0.02)
    return s.arrays(classes)
