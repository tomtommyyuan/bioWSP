# Hand-written ICU sepsis warning score

`weights.py` implements the specified model with 60 ReLU units. Every threshold
and weight is an explicit clinical judgment; there is no training, fitting,
data access, or randomness in `build()`. Feature and class names determine the
array indices. The `no_sepsis` logit is zero and the `sepsis` logit is the score.

The model adds capped contributions for fever or hypothermia, tachycardia,
tachypnea, hypotension, oxygenation impairment, elevated lactate, abnormal white
cell counts, and renal, hepatic, coagulation, and acid-base abnormalities.
Fever, respiration, and lactate receive relatively large weights. Correlated
measurements receive smaller individual weights. Each ramp uses two ReLUs to
remain flat beyond its severe endpoint, limiting the influence of outliers.
Three small, capped joint terms emphasize combinations of fever with heart or
respiratory rate, and low blood pressure with rapid breathing. They are graded
stress signals, not exact conjunctions or diagnostic criteria.

Age and pre-ICU hospital duration have small capped contributions. ICU duration
adds 0 at six hours, 0.45 at 24 hours, 0.90 at 72 hours, and at most 1.10 from
168 hours onward. This is a hand-set prior for accumulated risk and the task's
persistent positive labels. Five observation indicators add small monitoring
signals, totaling at most 0.37. Missing measurements retain the clinical
contribution of their carried-forward values. Sex, ICU type, and unused
measurements have zero weight.

The expected ranking advantage comes from combining several manifestations of
infection and organ dysfunction while limiting the effect of an isolated
abnormality. Normal imputed values do not trigger physiological risk terms.
The offset of -3.8 supplies a reference decision threshold; neither the score
nor its sigmoid is a validated probability.

Both checks passed: `python3 check.py` for the supplied structural check and
`python3 run.py verify_model.py` for deterministic synthetic checks of clinical
ordering, saturation, monotonicity, feature/class reordering, and missingness.
The checker confirmed array shapes `(2, 80)`, `(2,)`, `(60, 80)`, `(60,)`, and
`(2, 60)` for `W0`, `b`, `W1`, `b1`, and `W2`, respectively.
Synthetic examples are only sanity checks and are not used to estimate or fit
performance. No real patient data or development feedback was used.

AUROC, accuracy, sensitivity, specificity, and positive prediction rate remain
unknown until hidden evaluation. The input cannot reveal physiological trends,
the age of carried-forward measurements, suspected infection, or prior sepsis
onset. Chronic disease and noninfectious critical illness can produce similar
abnormalities, and treatment can normalize values after a positive label begins.
The model is an unvalidated benchmark entry, not a clinical decision system.
