import numpy as np


def build(features, classes):
    """Construct a fixed antepartum risk score; no fitting or external inputs.

    Every ramp is hand specified. A pair of ReLUs implements
    coefficient * clip(affine_input, 0, ceiling).
    Standardized-to-count conversions are approximate anchors from TASK.md,
    not estimates obtained from records.
    """
    idx = {name: i for i, name in enumerate(features)}
    required = (
        'MAGER', 'BMI', 'PRIORLIVE', 'PRIORDEAD', 'PRIORTERM',
        'RF_PDIAB', 'RF_PHYPE', 'missing__BMI', 'missing__PRIORLIVE',
        'missing__PRIORDEAD', 'missing__PRIORTERM',
        'missing__RF_PDIAB', 'missing__RF_PHYPE',
    )
    if len(features) != 13 or set(features) != set(required):
        raise ValueError('Expected the thirteen antepartum features')
    if len(classes) != 2 or set(classes) != {'no_nicu', 'nicu'}:
        raise ValueError('Expected no_nicu and nicu')

    positive = classes.index('nicu')
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    b[positive] = -2.65  # Approximate low-risk intercept; irrelevant to AUROC.
    rows, biases, outputs = [], [], []

    def ramp(coefficients, offset, ceiling, effect, missing=None):
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in coefficients.items():
            row[idx[name]] = coefficient
        if missing is not None:
            # Missing fields contain their median. This turns off both hinges
            # at all of the supplied imputation anchors, leaving only a prior.
            row[idx[missing]] -= 64.0
        rows.extend((row.copy(), row.copy()))
        biases.extend((offset, offset - ceiling))
        outputs.extend((effect, -effect))

    def field_ramp(name, slope, offset, ceiling, effect):
        ramp({name: slope}, offset, ceiling, effect,
             missing='missing__' + name)

    # Age: modest risk at younger ages, with a progressively steeper older tail.
    # Knots stay in standardized units because exact raw scaling is unavailable.
    ramp({'MAGER': -1.0}, -0.65, 2.05, 0.18)
    ramp({'MAGER': 1.0}, -0.25, 2.75, 0.10)
    ramp({'MAGER': 1.0}, -1.00, 2.00, 0.15)
    ramp({'MAGER': 1.0}, -1.85, 1.15, 0.15)

    # BMI: underweight and obesity contribute separately. Both tails plateau.
    field_ramp('BMI', -1.0, -1.15, 1.05, 0.40)
    field_ramp('BMI', 1.0, 0.40, 4.60, 0.12)
    field_ramp('BMI', 1.0, -0.50, 3.70, 0.04)
    field_ramp('BMI', 1.0, -1.30, 2.90, 0.05)

    # Approximately: live births = (z + .85)/.75. First birth is somewhat
    # riskier than one or two prior births; very high parity raises risk again.
    field_ramp('PRIORLIVE', -1.0 / 0.75, 1.0 - 0.85 / 0.75, 1.0, 0.20)
    field_ramp('PRIORLIVE', 1.0 / 0.75, 0.85 / 0.75 - 3.0, 4.0, 0.06)

    # Approximately: prior deaths = (z + .08)/5.90. A first death carries
    # most of the history effect, with diminishing additions up to three.
    field_ramp('PRIORDEAD', 1.0 / 5.90, 0.08 / 5.90, 1.0, 0.55)
    field_ramp('PRIORDEAD', 1.0 / 5.90, 0.08 / 5.90 - 1.0, 1.0, 0.25)
    field_ramp('PRIORDEAD', 1.0 / 5.90, 0.08 / 5.90 - 2.0, 1.0, 0.10)

    # The supplied termination anchors correspond approximately to 0 and 4.
    # This heterogeneous history warrants a smaller effect than prior death.
    term_step = (3.87 + 0.48) / 4.0
    field_ramp('PRIORTERM', 1.0 / term_step, 0.48 / term_step, 1.0, 0.12)
    field_ramp('PRIORTERM', 1.0 / term_step, 0.48 / term_step - 1.0, 3.0, 0.08)

    # Recover approximate binary states from the reported standardized levels.
    # These are the strongest effects: prematurity, growth abnormalities and
    # neonatal metabolic/respiratory morbidity can follow pre-existing disease.
    field_ramp('RF_PDIAB', 1.0 / 9.48, 0.11 / 9.48, 1.0, 1.25)
    field_ramp('RF_PHYPE', 1.0 / 5.97, 0.17 / 5.97, 1.0, 1.20)

    # Small older-age/first-birth interaction. One prior birth shifts its age
    # threshold upward by three standard deviations, removing it in practice.
    ramp({'MAGER': 1.0, 'PRIORLIVE': -3.0 / 0.75},
         -0.90 - 3.0 * 0.85 / 0.75, 2.0, 0.10,
         missing='missing__PRIORLIVE')

    # Unknown fields receive small fixed expected contributions, not the
    # measured effect of their imputed median or an unsupported missingness
    # penalty. Disease priors use the binary anchors to approximate prevalence.
    unknown_effects = {
        'BMI': 0.10,
        'PRIORLIVE': 0.09,
        'PRIORDEAD': 0.01,
        'PRIORTERM': 0.045,
        'RF_PDIAB': 1.25 * 0.11 / 9.48,
        'RF_PHYPE': 1.20 * 0.17 / 5.97,
    }
    for name, effect in unknown_effects.items():
        W0[positive, idx['missing__' + name]] = effect

    W2 = np.zeros((2, len(rows)), dtype=np.float64)
    W2[positive] = outputs
    return {
        'W0': W0,
        'b': b,
        'W1': np.asarray(rows, dtype=np.float64),
        'b1': np.asarray(biases, dtype=np.float64),
        'W2': W2,
    }
