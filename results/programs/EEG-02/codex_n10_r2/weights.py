import numpy as np


MODEL_NAME = '10_morphology_weighted'


def build(features, classes):
    """Bounded activation with stronger support for spike-and-wave morphology."""
    idx = {name: i for i, name in enumerate(features)}
    ictal = classes.index('ictal')
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    rows, biases, outputs = [], [], []

    def hinge(terms, bias, coefficient):
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in terms.items():
            row[idx[name]] = value
        rows.append(row)
        biases.append(bias)
        outputs.append(coefficient)

    def clipped(name, coefficient, low, high):
        b[ictal] += coefficient * low
        hinge({name: 1.0}, -low, coefficient)
        hinge({name: 1.0}, -high, -coefficient)

    b[ictal] = -9.0
    clipped('line_length_mean_rel_db', 0.7, -8.0, 12.0)
    clipped('line_length_max_rel_db', 0.3, -8.0, 12.0)
    clipped('rms_mean_rel_db', 0.2, -8.0, 10.0)
    hinge({'rms_mean_db': 1.0}, -42.0, -0.6)
    hinge({'rms_max_db': 1.0}, -52.0, -0.6)
    hinge({'gamma_mean_db': 1.0}, -25.0, -0.15)
    hinge({'mobility_mean_hz': 1.0}, -18.0, -0.15)
    hinge({'line_length_mean_db': -1.0}, 58.0, -0.25)

    # A slow wave with a sharp spike contains both slow and fast components:
    # unlike a sinusoid, it can have substantial Hjorth complexity.
    # The bounded morphology contribution can outweigh several dB of pure
    # amplitude evidence, so very large smooth waves do not dominate by size.
    clipped('complexity_mean', 2.0, 2.0, 5.5)
    clipped('complexity_max', 0.5, 3.0, 9.0)
    clipped('entropy_mean', 8.0, 0.45, 0.85)
    b[ictal] -= 6.0 + 2.5 + 5.6

    W2 = np.zeros((len(classes), len(rows)), dtype=np.float64)
    W2[ictal] = outputs
    return {'W0': W0, 'b': b, 'W1': np.array(rows),
            'b1': np.array(biases), 'W2': W2}
