import numpy as np

# Physiology: imagining a movement of one hand desynchronises (ERD) the mu and beta
# rhythms over the contralateral sensorimotor cortex, strongest at C3 (right hand)
# and C4 (left hand). So for right-fist imagery the change from baseline at the left
# hemisphere is more negative than at the right: (left - right) ERD < 0.
# The score for `right_fist` is therefore minus a weighted sum of the left-minus-right
# ERD lateralisation features. Within-trial baseline-relative features are used
# because absolute power and absolute asymmetry vary hugely between people
# (skull, electrode impedance, artefacts) and no calibration is available.

# weights on <band>_<left>_minus_<right>_erd_db (score toward right_fist = -w * value)
LAT_ERD = {
    'mu_C3_minus_C4_erd_db': 1.0,
    'mu_CP3_minus_CP4_erd_db': 0.8,
    'mu_FC3_minus_FC4_erd_db': 0.4,
    'beta_C3_minus_C4_erd_db': 1.0,
    'beta_CP3_minus_CP4_erd_db': 0.8,
    'beta_FC3_minus_FC4_erd_db': 0.4,
    'mu_C3_minus_C4_db': 0.15,
    'mu_CP3_minus_CP4_db': 0.1,
    'beta_C3_minus_C4_db': 0.15,
    'beta_CP3_minus_CP4_db': 0.1,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    ci = {c: i for i, c in enumerate(classes)}
    r, l = ci['right_fist'], ci['left_fist']
    w = np.zeros(len(features))
    for name, v in LAT_ERD.items():
        w[idx[name]] -= v
    W0 = np.zeros((2, len(features)))
    W0[r] = 0.5 * w
    W0[l] = -0.5 * w
    b = np.zeros(2)
    return {'W0': W0, 'b': b}
