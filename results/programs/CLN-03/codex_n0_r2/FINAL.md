# Hand-written ICU mortality score

`weights.py` implements a deterministic NumPy model with 159 inputs, two
output logits, and 64 ReLU units. The survivor logit is zero; the death logit
is the risk score. All coefficients and thresholds are hand-written clinical
judgments. No patients, outcomes, fitting, optimization, or external sources
were used.

The hidden layer implements 32 bounded, piecewise-linear risk terms. Each
uses two ReLUs to compute `effect * clip((value-start)/(end-start), 0, 1)`.
Risk increases with age, impaired consciousness, elevated lactate and BUN,
acidosis, hypotension, respiratory failure, and other organ abnormalities.
Sodium, potassium, heart rate, temperature, glucose, and white cell count
have separate penalties for their low and high tails.

Most terms combine the last measurement with an adverse extreme, giving
the last measurement more weight. This preserves evidence of early illness
while emphasizing persistent dysfunction and reducing the influence of an
isolated extreme. Every continuous-input contribution is capped. GCS also
uses the best observed value to distinguish persistent impairment from a
temporary low score. Cardiac surgery receives a lower baseline and a small
allowance for sedation in its main GCS term.

Respiratory risk includes documented ventilation, sustained oxygen support,
low arterial oxygen, and an approximate oxygenation deficit based on
`250 * FiO2_last - PaO2_last`. The latter is disabled for missing components
over their physiological ranges. Maximum FiO2 is omitted because brief
preoxygenation is common. The final FiO2 and PaO2 can still be from different
times; this term consequently has a limited weight.

Invasive and noninvasive mean pressure each receive a partial contribution
to avoid giving two full penalties for the same hypotension. Correlated
renal and acid-base measurements likewise share moderate weights. The
urine term gives only a small penalty when even the maximum charted volume
is tiny: it does not interpret individual entries as hourly output or infer
a 48-hour total. Missing values generally produce no physiological penalty;
documented ventilation and lactate measurement have small additional
effects. Sex, height, weight, and several less interpretable measurements
are unused.

The expected ranking comes from established clinical relationships between
age, persistent physiological derangement, organ failure, and mortality.
The caps and conservative handling of redundant or ambiguous measurements
should improve robustness to this dataset's recording artifacts. This is
not a fitted implementation of an established clinical scoring system.
Neither discrimination nor calibration can be established without real
evaluation. The intercept is a rough convention; it does not affect AUROC,
and the zero-score decision threshold is not validated.

Both `python3 check.py` and `python3 run.py verify_model.py` passed. The
structural checker confirmed finite weights with the required dimensions
and 64 hidden units. The synthetic checks covered severity directions,
improvement versus persistence, postoperative sedation, outlier caps,
missing values, deterministic output, and feature/class name lookup.
Synthetic cases do not estimate AUROC.
