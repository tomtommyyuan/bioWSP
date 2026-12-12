import numpy as np


def build(features, classes):
    """Return fixed, hand-written weights predicting signed FEV1 change in mL.

    Inputs are already standardized. With a=age, v=baseline FVC,
    r=baseline FEV1/FVC, and w=wheeze, the prediction is:

        143 - 20*a + 35*v - 50*r + 15*w
            - 50*relu(-r + 0.5*a - 1.5) + 50*relu(r - 1)

    No fitting, random state, file access, or dependence on class labels.
    """
    idx = {name: i for i, name in enumerate(features)}
    linear = np.zeros((1, len(features)), dtype=np.float64)
    coefficients = {
        # Younger adults tend to have more reversible airway narrowing.
        'age_years': -20.0,
        # Larger lungs support larger changes measured in absolute mL.
        'baseline_fvc_ml': 35.0,
        # Lower FEV1/FVC allows greater improvement, subject to saturation.
        'baseline_fev1_fvc': -50.0,
        # A modest symptom contribution avoids treating wheeze as diagnostic.
        'wheeze_past_year': 15.0,
    }
    for name, value in coefficients.items():
        linear[0, idx[name]] = value
    hidden = np.zeros((2, len(features)), dtype=np.float64)
    # Saturate the obstruction contribution earlier in older adults.
    hidden[0, idx['baseline_fev1_fvc']] = -1.0
    hidden[0, idx['age_years']] = 0.5
    # Saturate the reduction when the baseline ratio is already high.
    hidden[1, idx['baseline_fev1_fvc']] = 1.0
    return {
        'W0': linear,
        'b': np.array([143.0], dtype=np.float64),
        'W1': hidden,
        'b1': np.array([-1.5, -1.0], dtype=np.float64),
        'W2': np.array([[-50.0, 50.0]], dtype=np.float64),
    }
